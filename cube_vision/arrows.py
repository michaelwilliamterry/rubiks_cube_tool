"""Step 4: draw the next move on the live cube.

For a move of face X:
  - if X itself is in view: a curved arrow around its center sticker, clockwise or
    counter-clockwise as seen looking at X (rotations preserve handedness, so "clockwise" in
    the face's observed frame is clockwise in the net too); half turns get a "2";
  - on every visible face next to X: a straight arrow along the strip of three stickers that
    belongs to X's layer, pointing the way those stickers travel;
  - if none of those faces is in view, draw_move returns False and the app asks the user to
    show face X.
Arrows are drawn with each face's fitted homography, so they lie on the real stickers.
"""

import cv2
import numpy as np

from . import cube
from .faces import PITCH_MM, project
from .orient import rot_cw

ARROW = (180, 40, 255)        # BGR hot pink
OUTLINE = (0, 0, 0)


def _mm(o, row, col):
    """Canonical (row, col) -- floats allowed -- to the face's observed plane in mm."""
    r, c = rot_cw(row, col, o.rot)          # rot_cw is linear, so it works on floats too
    return [(c - 1) * PITCH_MM, (r - 1) * PITCH_MM]


def _poly(img, pts, closed=False, head=True):
    pts = np.round(np.asarray(pts) * 16).astype(np.int32)
    for col, th in ((OUTLINE, 9), (ARROW, 5)):
        cv2.polylines(img, [pts], closed, col, th, cv2.LINE_AA, shift=4)
        if head and len(pts) >= 2:
            tip, prev = pts[-1].astype(float), pts[-2].astype(float)
            d = tip - prev
            d /= np.linalg.norm(d) + 1e-9
            n = np.array([-d[1], d[0]])
            length_px = np.linalg.norm(pts[0] - pts[-1]) / 16
            size = 16 * max(10.0, 0.15 * length_px)          # arrowhead length, in 1/16 px
            wing = np.array([tip - size * d + 0.6 * size * n, tip, tip - size * d - 0.6 * size * n])
            cv2.polylines(img, [np.round(wing).astype(np.int32)], False, col, th, cv2.LINE_AA, shift=4)


def _label(img, text, at):
    org = (int(at[0]) - 8, int(at[1]) + 8)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, OUTLINE, 6, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.9, ARROW, 2, cv2.LINE_AA)


def _face_arrow(img, o, move):
    """Curved arrow around the center of the face being turned."""
    q = {"": 1, "2": 2, "'": 3}[move[1:]]
    sign = -1 if q == 3 else 1                      # +angle = clockwise (y points down)
    t = np.radians(np.linspace(-135, -135 + sign * 270, 40))
    R = 0.95 * PITCH_MM
    pts = project(o.face.H, np.column_stack([R * np.cos(t), R * np.sin(t)]))
    _poly(img, pts)
    if q == 2:
        _label(img, "2", pts[-1] + (pts[-1] - pts[-6]) * 1.2)


def strip_canonical(move, Y):
    """The strip of face Y that belongs to move's layer, as an arrow in Y's canonical (net)
    coordinates: (start (row, col), end (row, col)) floats, pointing the way the stickers
    travel. The end runs a little past the face edge."""
    X = move[0]
    side = cube.NEIGHBORS[Y].index(X)               # where X's layer touches this face
    # Where the strip's stickers go: follow one quarter turn in the move's direction (a half
    # turn is shown as a quarter turn plus "2").
    quarter = X if move[1:] in ("", "2") else X + "'"
    perm = cube.MOVES[quarter]
    mid = {0: (0, 1), 1: (1, 2), 2: (2, 1), 3: (1, 0)}[side]
    dst = perm.index(cube.facelet(Y, *mid))         # new[dst] = old[src]
    toward = cube.NEIGHBORS[Y].index(cube.FACES[dst // 9])   # side of Y facing that face
    fixed = {0: 0, 1: 2, 2: 2, 3: 0}[side]          # strip row (sides 0/2) or column (1/3)
    # Toward right/bottom (sides 1/2): from index 0 to just past index 2; else the reverse.
    a, b = (0.0, 2.45) if toward in (1, 2) else (2.0, -0.45)
    if side in (0, 2):                              # horizontal strip: varies along columns
        return (fixed, a), (fixed, b)
    return (a, fixed), (b, fixed)                   # vertical strip: varies along rows


def _strip_arrow(img, o, move):
    """Arrow along the strip of the turning layer on a neighbouring face."""
    (r0, c0), (r1, c1) = strip_canonical(move, o.letter)
    line = np.linspace(_mm(o, r0, c0), _mm(o, r1, c1), 12)
    img_pts = project(o.face.H, line)
    _poly(img, img_pts)
    if move.endswith("2"):
        _label(img, "2", img_pts[-1] + (img_pts[-1] - img_pts[-4]) * 0.9)


def draw_move(img, oriented, move):
    """Draw `move` on every visible face it involves. Returns True if anything was drawn."""
    drawn = False
    for o in oriented:
        if o.letter is None or o.rot is None:
            continue
        if o.letter == move[0]:
            _face_arrow(img, o, move)
            drawn = True
        elif move[0] in cube.NEIGHBORS[o.letter]:
            _strip_arrow(img, o, move)
            drawn = True
    return drawn


# ---------------------------------------------------------------- cube net + confirmation

def draw_move_on_net(img, layout, move, color=ARROW):
    """Thin version of the same arrows on the cube net (always visible, even when the cube
    isn't): curved arrow on the turning face, strip arrows on its four neighbours.
    layout: net.net_layout(...) -> (face -> (x, y) of its top-left cell, cell, gap)."""
    pos, cell, gap = layout
    step = cell + gap

    def px(face, r, c):
        fx, fy = pos[face]
        return (fx + c * step + cell / 2, fy + r * step + cell / 2)

    def poly(pts):
        pts = np.round(np.asarray(pts) * 16).astype(np.int32)
        cv2.polylines(img, [pts], False, color, 1, cv2.LINE_AA, shift=4)
        tip, prev = pts[-1].astype(float), pts[-2].astype(float)
        d = (tip - prev) / (np.linalg.norm(tip - prev) + 1e-9)
        n = np.array([-d[1], d[0]])
        size = 16 * 5
        wing = np.array([tip - size * d + 0.6 * size * n, tip, tip - size * d - 0.6 * size * n])
        cv2.polylines(img, [np.round(wing).astype(np.int32)], False, color, 1, cv2.LINE_AA, shift=4)

    X = move[0]
    q = {"": 1, "2": 2, "'": 3}[move[1:]]
    sign = -1 if q == 3 else 1
    t = np.radians(np.linspace(-135, -135 + sign * 270, 30))
    cx, cy = px(X, 1, 1)
    R = 0.95 * step
    poly(np.column_stack([cx + R * np.cos(t), cy + R * np.sin(t)]))
    for Y in cube.NEIGHBORS[X]:
        (r0, c0), (r1, c1) = strip_canonical(move, Y)
        poly([px(Y, r0, c0), px(Y, r1, c1)])
    if q == 2:
        cv2.putText(img, "2", (int(cx + R) + 2, int(cy - R)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)


def draw_check(img, center, size, strength=1.0):
    """A big green check mark (strength 0..1 fades it out)."""
    cx, cy = center
    pts = np.array([[cx - 0.5 * size, cy], [cx - 0.15 * size, cy + 0.35 * size],
                    [cx + 0.55 * size, cy - 0.45 * size]])
    pts = np.round(pts * 16).astype(np.int32)
    overlay = img.copy()
    cv2.polylines(overlay, [pts], False, (0, 0, 0), int(size * 0.22), cv2.LINE_AA, shift=4)
    cv2.polylines(overlay, [pts], False, (60, 220, 60), int(size * 0.14), cv2.LINE_AA, shift=4)
    cv2.addWeighted(overlay, strength, img, 1 - strength, 0, dst=img)
