"""Cube model: facelet numbering, face adjacency and pieces (kociemba conventions).

Facelets are numbered 0..53: U 0-8, R 9-17, F 18-26, D 27-35, L 36-44, B 45-53. Within a
face, index = 3 * row + col with the face seen from outside in the standard net:

              U
            L F R B
              D

so U's bottom row touches F's top row, F's right column touches R's left column, and so on.
This matches the facelet string the kociemba solver takes.
"""

FACES = "URFDLB"
OPPOSITE = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}

# Standard color scheme of this cube (confirmed from snapshots, see CLAUDE.md).
CENTER_COLOR = {"U": "white", "D": "yellow", "F": "green", "B": "blue", "R": "red", "L": "orange"}
COLOR_FACE = {c: f for f, c in CENTER_COLOR.items()}

# Neighbouring face on each side of a face in its net orientation: (top, right, bottom, left).
SIDES = ("top", "right", "bottom", "left")
NEIGHBORS = {
    "U": ("B", "R", "F", "L"),
    "R": ("U", "B", "D", "F"),
    "F": ("U", "R", "D", "L"),
    "D": ("F", "R", "B", "L"),
    "L": ("U", "F", "D", "B"),
    "B": ("U", "L", "D", "R"),
}


def facelet(face, row, col):
    return 9 * FACES.index(face) + 3 * row + col


def _f(name):
    """'U9' style kociemba name (1-based) -> facelet index."""
    return 9 * FACES.index(name[0]) + int(name[1:]) - 1


CORNERS = [tuple(_f(n) for n in c) for c in (
    ("U9", "R1", "F3"), ("U7", "F1", "L3"), ("U1", "L1", "B3"), ("U3", "B1", "R3"),
    ("D3", "F9", "R7"), ("D1", "L9", "F7"), ("D7", "B9", "L7"), ("D9", "R9", "B7"))]
EDGES = [tuple(_f(n) for n in e) for e in (
    ("U6", "R2"), ("U8", "F2"), ("U4", "L2"), ("U2", "B2"),
    ("D6", "R8"), ("D2", "F8"), ("D4", "L8"), ("D8", "B8"),
    ("F6", "R4"), ("F4", "L6"), ("B6", "L4"), ("B4", "R6"))]


def piece_problems(colors):
    """Check observed colors (dict facelet -> color) for pieces that can't exist: a piece with
    two stickers of the same color or of opposite colors. Returns a list of offending pieces."""
    opp = {CENTER_COLOR[f]: CENTER_COLOR[OPPOSITE[f]] for f in FACES}
    bad = []
    for piece in CORNERS + EDGES:
        cs = [colors[i] for i in piece if colors.get(i)]
        for a in range(len(cs)):
            for b in range(a + 1, len(cs)):
                if cs[a] == cs[b] or opp[cs[a]] == cs[b]:
                    bad.append(piece)
                    break
            else:
                continue
            break
    return bad


# ---------------------------------------------------------------- moves

# Each face in its net orientation: outward normal, "right" and "down" directions in 3D
# (x = toward R, y = toward U, z = toward F).
_FRAME = {
    "U": ((0, 1, 0), (1, 0, 0), (0, 0, 1)),
    "R": ((1, 0, 0), (0, 0, -1), (0, -1, 0)),
    "F": ((0, 0, 1), (1, 0, 0), (0, -1, 0)),
    "D": ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
    "L": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "B": ((0, 0, -1), (-1, 0, 0), (0, -1, 0)),
}


def _facelet_geometry():
    """facelet index -> (cubie position, outward normal), integer 3-vectors."""
    geo = {}
    for f in FACES:
        n, right, down = (tuple(v) for v in _FRAME[f])
        for r in range(3):
            for c in range(3):
                pos = tuple(n[k] + (c - 1) * right[k] + (r - 1) * down[k] for k in range(3))
                geo[facelet(f, r, c)] = (pos, n)
    return geo


def _rotate(v, axis, quarter_turns):
    """Rotate integer vector v about a coordinate axis (given as a unit vector, right-hand
    rule) by quarter_turns * 90 degrees."""
    x, y, z = v
    a = [i for i in range(3) if axis[i]][0]
    s = axis[a]
    for _ in range(quarter_turns % 4):
        if a == 0:
            y, z = -s * z, s * y
        elif a == 1:
            z, x = -s * x, s * z
        else:
            x, y = -s * y, s * x
    return (x, y, z)


def _make_moves():
    geo = _facelet_geometry()
    index = {g: i for i, g in geo.items()}
    moves = {}
    for f in FACES:
        n = _FRAME[f][0]
        for suffix, turns in (("", -1), ("2", 2), ("'", 1)):   # clockwise seen from outside = -90 deg
            perm = list(range(54))                           # new[i] = old[perm[i]]
            for i, (pos, nrm) in geo.items():
                if sum(pos[k] * n[k] for k in range(3)) == 1:   # in this face's layer
                    j = index[(_rotate(pos, n, turns), _rotate(nrm, n, turns))]
                    perm[j] = i
            moves[f + suffix] = tuple(perm)
    return moves


MOVES = _make_moves()                 # "U", "U2", "U'", ... -> permutation tuple
MOVE_NAMES = list(MOVES)


def apply(state, move):
    """state: sequence of 54 colors (or face letters); returns the state after `move`."""
    p = MOVES[move]
    return tuple(state[p[i]] for i in range(54))


def apply_seq(state, seq):
    for m in seq.split() if isinstance(seq, str) else seq:
        state = apply(state, m)
    return state


def solved_state():
    return tuple(CENTER_COLOR[FACES[i // 9]] for i in range(54))


def describe(move):
    """'R'' -> 'red face counter-clockwise'."""
    face, suffix = move[0], move[1:]
    turn = {"": "clockwise", "'": "counter-clockwise", "2": "half turn"}[suffix]
    return f"{CENTER_COLOR[face]} face {turn}"
