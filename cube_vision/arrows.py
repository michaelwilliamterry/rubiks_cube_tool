"""Step 4: draw the next move on the live cube.

For a move of face X, in X's color (drawing via ui.draw_arrow):
  - if X itself is in view: a curved arrow around its center sticker, clockwise or
    counter-clockwise as seen looking at X (rotations preserve handedness, so "clockwise" in
    the face's observed frame is clockwise in the net too); half turns get a "2" in its middle;
  - on every visible face next to X: a straight arrow along the strip of three stickers that
    belongs to X's layer, pointing the way those stickers travel;
  - if none of those faces is in view, draw_move returns False and the app asks the user to
    show face X.
Arrows are drawn with each face's fitted homography, so they lie on the real stickers; img
is the display image (camera frame scaled by ui.SCALE).
strip_canonical is shared with the arrows on the cube net (ui.draw_net_move).
"""

import numpy as np

from . import cube
from .faces import PITCH_MM, project
from .orient import rot_cw

def _mm(o, row, col):
    """Canonical (row, col) -- floats allowed -- to the face's observed plane in mm."""
    r, c = rot_cw(row, col, o.rot)          # rot_cw is linear, so it works on floats too
    return [(c - 1) * PITCH_MM, (r - 1) * PITCH_MM]


def _face_color(move):
    from .ui import FACE_BGR, FACE_RGB
    name = cube.CENTER_COLOR[move[0]]
    return FACE_BGR[name], FACE_RGB[name]


def _face_arrow(img, o, move):
    """Curved arrow around the center of the face being turned, in that face's color."""
    from . import ui
    bgr, rgb = _face_color(move)
    q = {"": 1, "2": 2, "'": 3}[move[1:]]
    sign = -1 if q == 3 else 1                      # +angle = clockwise (y points down)
    t = np.radians(np.linspace(-135, -135 + sign * 270, 48))
    R = 0.95 * PITCH_MM
    pts = project(o.face.H, np.column_stack([R * np.cos(t), R * np.sin(t)])) * ui.SCALE
    ui.draw_arrow(img, pts, bgr)
    if q == 2:                                      # one "2" in the middle of the curved arrow
        ui.label(img, "2", project(o.face.H, [[0.0, 0.0]])[0] * ui.SCALE, rgb)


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
    """Arrow along the strip of the turning layer on a neighbouring face, in the turning
    face's color (half turns are labelled once, on the face itself, and in the capsule)."""
    from . import ui
    bgr, _ = _face_color(move)
    (r0, c0), (r1, c1) = strip_canonical(move, o.letter)
    line = np.linspace(_mm(o, r0, c0), _mm(o, r1, c1), 12)
    img_pts = project(o.face.H, line) * ui.SCALE    # camera px -> display px
    ui.draw_arrow(img, img_pts, bgr)


def draw_move(img, oriented, move):
    """Draw `move` on every visible face it involves. Returns True if anything was drawn."""
    drawn = False
    for o in oriented:
        if o.letter is None:
            continue
        if o.letter == move[0]:                     # the curved arrow needs no rotation
            _face_arrow(img, o, move)
            drawn = True
        elif o.rot is not None and move[0] in cube.NEIGHBORS[o.letter]:
            _strip_arrow(img, o, move)
            drawn = True
    return drawn
