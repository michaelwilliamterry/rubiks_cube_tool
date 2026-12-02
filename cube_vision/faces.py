"""Step 2b: group detected stickers into faces and give each a row/column.

Idea: stickers on one face are copies of one another on a regular grid (pitch 18.67 mm,
sticker 15 mm). Each square sticker's two edge vectors give a local frame; scaling them by
pitch/sticker gives the step to the neighbouring sticker. Two stickers are linked when one
sits at a whole-number grid offset from the other in that frame *and* their edge directions
agree (so a sticker on the adjoining face, which has different edge directions, is not
linked). Linked groups are faces.

Row/column within the face (0..2) come from, in order of strength:
  - the round center sticker, which must be at (1, 1);
  - the group spanning all three rows/columns;
  - edge stickers on this cube, whose one curved side faces the center;
  - corner stickers (all sides straight) sitting at grid corners.
The face's own rotation (which way is "up") is still arbitrary here; step 2d fixes it.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .stickers import Sticker

CUBE_MM = 56.0
PITCH_MM = CUBE_MM / 3          # 18.67 mm between sticker centers
STICKER_MM = 15.0               # physical sticker size
# Detected outlines are smaller than the physical sticker (the color-edge cut trims ~1-2 px
# all round); fitting real faces gives the best homography at 13.5-14 mm, so model the
# *detected* outline at this size.
DETECTED_MM = 13.75
STEP = PITCH_MM / DETECTED_MM   # neighbour offset in units of a detected sticker's edge length

OFFSET_TOL = 0.28               # how close to a whole grid offset (in grid units)
GROW_TOL = 0.3                  # same, when growing a face with its fitted homography
CORNER_TOL = 0.3                # predicted vs detected corners, in sticker side lengths
ANGLE_TOL = np.radians(16)      # edge directions of linked stickers must agree this well
LEN_RATIO = (0.6, 1.65)         # ...and edge lengths this well
EDGE_BULGE = 0.03               # curved side: max deviation / side length (edges 0.03-0.15)
CORNER_BULGE = 0.018            # all sides straighter than this: corner sticker (<= 0.014)

GRID = (180, 40, 255)           # BGR hot pink for the optional debug grid
UNRESOLVED = (0, 200, 255)      # BGR amber: labels/grid of faces whose rows/columns aren't pinned down


@dataclass
class FaceSticker:
    sticker: Sticker
    row: int
    col: int
    corners: np.ndarray | None   # (4, 2) image corners matching MODEL_CORNERS order; None if round


@dataclass
class Face:
    members: list = field(default_factory=list)   # FaceSticker
    H: np.ndarray | None = None                    # face plane (mm, origin at face center) -> image
    resolved: bool = False                         # rows/columns pinned to 0..2
    reproj_px: float = 0.0


# Corners of a sticker around its center in face-plane mm, in aligned quad order:
# q0 top-left, q1 top-right, q2 bottom-right, q3 bottom-left (x = column, y = row direction).
MODEL_CORNERS = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], np.float64) * DETECTED_MM / 2


def sticker_center_mm(row, col):
    return np.array([(col - 1) * PITCH_MM, (row - 1) * PITCH_MM])


# ---------------------------------------------------------------- per-sticker geometry

def axes(quad):
    """Edge vectors U (q0->q1 direction) and V (q0->q3 direction), averaged over opposite sides."""
    U = ((quad[1] - quad[0]) + (quad[2] - quad[3])) / 2
    V = ((quad[3] - quad[0]) + (quad[2] - quad[1])) / 2
    return U, V


def rolled_axes(U, V, k):
    """Axes after rolling the quad's corner order by k (rotating its frame by 90 deg steps)."""
    for _ in range(k % 4):
        U, V = V, -U
    return U, V


def best_roll(U, V, A, B):
    """Roll k that best aligns (U, V) with reference axes (A, B); returns (k, angle error)."""
    best = (0, np.inf)
    for k in range(4):
        u, v = rolled_axes(U, V, k)
        err = max(angle(u, A), angle(v, B))
        if err < best[1]:
            best = (k, err)
    return best


def angle(a, b):
    c = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9)
    return np.arccos(np.clip(c, -1, 1))


def side_bulges(st):
    """Max deviation of the contour from each quad side, relative to that side's length
    (cached on the sticker: it's asked for repeatedly while resolving rows/columns)."""
    cached = getattr(st, "_bulges", None)
    if cached is None:
        cached = st._bulges = _side_bulges(st)
    return cached


def _side_bulges(st):
    pts = st.contour.reshape(-1, 2).astype(np.float64)
    q, out = st.quad, []
    for i in range(4):
        a, b = q[i], q[(i + 1) % 4]
        ab = b - a
        L = np.linalg.norm(ab)
        rel = pts - a
        t = rel @ ab / (L * L)
        dist = (ab[0] * rel[:, 1] - ab[1] * rel[:, 0]) / L
        sel = (t > 0.2) & (t < 0.8) & (np.abs(dist) < 0.35 * L)
        out.append(np.abs(dist[sel]).max() / L if sel.any() else 0.0)
    return np.array(out)


# ---------------------------------------------------------------- grouping

def _pairwise_offsets(squares):
    """For every ordered pair (i, j): is sj's shape compatible with si's frame, and sj's
    fractional grid offset in si's frame (edge directions within ANGLE_TOL under the best
    90-degree roll, edge lengths within LEN_RATIO), for all pairs at once."""
    n = len(squares)
    U = np.array([axes(q.quad)[0] for q in squares])            # (n, 2)
    V = np.array([axes(q.quad)[1] for q in squares])
    C = np.array([q.center for q in squares])
    # j's axes under each of the 4 rolls: (U,V), (V,-U), (-U,-V), (-V,U)  -> (n, 4, 2)
    Ur = np.stack([U, V, -U, -V], axis=1)
    Vr = np.stack([V, -U, -V, U], axis=1)
    nU = np.linalg.norm(U, axis=1) + 1e-9
    nV = np.linalg.norm(V, axis=1) + 1e-9
    nUr = np.linalg.norm(Ur, axis=2) + 1e-9                     # (n, 4)
    nVr = np.linalg.norm(Vr, axis=2) + 1e-9
    cu = np.einsum("id,jkd->ijk", U, Ur) / (nU[:, None, None] * nUr[None])
    cv = np.einsum("id,jkd->ijk", V, Vr) / (nV[:, None, None] * nVr[None])
    err = np.maximum(np.arccos(np.clip(cu, -1, 1)), np.arccos(np.clip(cv, -1, 1)))   # (n, n, 4)
    k = np.argmin(err, axis=2)                                   # first best roll, as before
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    ok = err[ii, jj, k] <= ANGLE_TOL
    ru = nUr[jj, k] / nU[:, None]
    rv = nVr[jj, k] / nV[:, None]
    ok &= (LEN_RATIO[0] < ru) & (ru < LEN_RATIO[1]) & (LEN_RATIO[0] < rv) & (rv < LEN_RATIO[1])
    M = np.stack([U * STEP, V * STEP], axis=2)                   # (n, 2, 2) columns U, V
    det = np.linalg.det(M)
    ok &= (np.abs(det) > 1e-9)[:, None]
    Minv = np.linalg.inv(np.where(np.abs(det)[:, None, None] > 1e-9, M, np.eye(2)))
    off = np.einsum("iab,ijb->ija", Minv, C[None, :, :] - C[:, None, :])   # (n, n, 2)
    return ok, off


def link_stickers(squares):
    """Adjacency: i -> list of (j, Chebyshev distance) for stickers on a common grid."""
    n = len(squares)
    links = {i: [] for i in range(n)}
    if n < 2:
        return links
    ok, off = _pairwise_offsets(squares)
    r = np.round(off)
    cheb = np.max(np.abs(r), axis=2)
    tol = OFFSET_TOL + 0.06 * (cheb - 1)            # perspective makes far offsets less exact
    fwd = ok & (cheb > 0) & (cheb <= 2) & (np.max(np.abs(off - r), axis=2) <= tol)
    ab = np.abs(off)
    back_err = np.max(np.abs(ab - np.round(ab)), axis=2)
    # Must hold from j's side too (guards against one sticker's skewed quad).
    both = fwd & ok.T & (back_err.T <= tol)
    for i, j in zip(*np.nonzero(np.triu(both, 1))):
        links[int(i)].append((int(j), int(cheb[i, j])))
        links[int(j)].append((int(i), int(cheb[i, j])))
    return links


_ROLL = [np.roll(np.arange(4), -k) for k in range(4)]


def aligned_corners(quad, roll):
    """The quad's corners re-ordered so corner 0 is the face's top-left (np.roll(quad, -roll))."""
    return quad[_ROLL[roll % 4]]


def fit_homography(entries, robust=True):
    """entries: list of (model_xy (n,2), image_xy (n,2)). Face plane mm -> image.
    robust=False skips RANSAC (faster; tried for face growth but changed grouping on 4 of 49
    snapshots, so growth still uses RANSAC until that is checked)."""
    src = np.vstack([e[0] for e in entries]).astype(np.float64)
    dst = np.vstack([e[1] for e in entries]).astype(np.float64)
    if len(src) < 4:
        return None, np.inf
    method = cv2.RANSAC if robust and len(src) >= 12 else 0
    H, _ = cv2.findHomography(src, dst, method, 4.0)
    if H is None:
        return None, np.inf
    proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
    return H, float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))


def edge_direction(st, roll):
    """For an edge sticker, the grid step (dcol, drow) from it toward the face center."""
    b = side_bulges(st)
    order = np.argsort(b)[::-1]
    if b[order[0]] < EDGE_BULGE or b[order[0]] < 1.8 * b[order[1]]:
        return None
    side = (order[0] - roll) % 4           # side index in the aligned frame
    return [(0, -1), (1, 0), (0, 1), (-1, 0)][side]   # top, right, bottom, left


def is_corner_shape(st):
    return side_bulges(st).max() < CORNER_BULGE


def resolve_offset(coord, rolls, squares, center_rel):
    """Choose the shift that puts every sticker in 0..2. Returns (shift, resolved)."""
    pts = np.array(list(coord.values()) + ([center_rel] if center_rel is not None else []))
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    options = [np.array([sx, sy]) for sx in range(-lo[0], 3 - hi[0]) for sy in range(-lo[1], 3 - hi[1])]
    if center_rel is not None:
        shift = np.array([1, 1]) - center_rel
        return (shift, True) if any(np.array_equal(shift, o) for o in options) else (None, False)
    if not options:
        return None, False
    if len(options) == 1:
        return options[0], True
    scores = []
    for sh in options:
        score = 0.0
        for i, c in coord.items():
            cc = c + sh
            d = edge_direction(squares[i], rolls[i])
            if d is not None:
                score += 2 if tuple(cc + d) == (1, 1) else -2
            elif is_corner_shape(squares[i]):
                score += 1 if (cc[0] in (0, 2) and cc[1] in (0, 2)) else -1
        scores.append(score)
    order = np.argsort(scores)[::-1]
    best = options[order[0]]
    resolved = scores[order[0]] >= 2 and (len(order) == 1 or scores[order[0]] > scores[order[1]])
    return best, resolved


def match_cells(H, Hinv, squares, idx, taken_cells):
    """For candidate stickers idx: where each would sit on this face's grid, if it fits.
    Returns a list of (error, cell, roll, index). One batched projection filters by
    position; only the few survivors get the corner check."""
    if not idx:
        return []
    centers = np.array([squares[i].center for i in idx], np.float64).reshape(-1, 1, 2)
    g = cv2.perspectiveTransform(centers, Hinv).reshape(-1, 2) / PITCH_MM
    out = []
    for n, i in enumerate(idx):
        if not np.all(np.isfinite(g[n])):
            continue
        gi = np.round(g[n]).astype(int)
        pos_err = float(np.max(np.abs(g[n] - gi)))
        if pos_err > GROW_TOL or tuple(gi) in taken_cells:
            continue
        pts = np.array(list(taken_cells) + [tuple(gi)])
        if np.ptp(pts, axis=0).max() > 2:
            continue                      # would make the face bigger than 3x3
        st = squares[i]
        pred = project(H, MODEL_CORNERS + gi * PITCH_MM)
        side = np.sqrt(max(cv2.contourArea(st.quad.astype(np.float32)), 1.0))
        d = [np.mean(np.linalg.norm(aligned_corners(st.quad, k) - pred, axis=1)) / side for k in range(4)]
        k = int(np.argmin(d))
        if d[k] > CORNER_TOL:
            continue                      # right place, wrong shape: probably another face
        out.append((pos_err + d[k], gi, k, i))
    return out


def grow_face(seed_i, seed_j, squares, rounds, free):
    """Grow a face from two linked squares by repeatedly fitting the face's homography
    (which models perspective) and attaching the best-fitting free sticker."""
    Ui, Vi = axes(squares[seed_i].quad)
    Uj, Vj = axes(squares[seed_j].quad)
    kj, _ = best_roll(Uj, Vj, Ui, Vi)
    M = np.column_stack([Ui * STEP, Vi * STEP])
    off = np.round(np.linalg.solve(M, squares[seed_j].center - squares[seed_i].center)).astype(int)
    coord, rolls = {seed_i: np.array([0, 0]), seed_j: off}, {seed_i: 0, seed_j: kj}

    def fit():
        return fit_homography([(MODEL_CORNERS + c * PITCH_MM, aligned_corners(squares[i].quad, rolls[i]))
                               for i, c in coord.items()])[0]

    H = fit()
    while H is not None:
        Hinv = np.linalg.inv(H)
        taken = {tuple(c) for c in coord.values()}
        cands = match_cells(H, Hinv, squares, [i for i in free if i not in coord], taken)
        if not cands:
            break
        err, cell, roll, i = min(cands, key=lambda t: t[0])
        coord[i], rolls[i] = cell, roll
        H_new = fit()
        if H_new is None:
            del coord[i], rolls[i]
            break
        H = H_new
    if H is None:
        return None

    center, center_rel = None, None
    Hinv = np.linalg.inv(H)
    taken = {tuple(c) for c in coord.values()}
    for r in rounds:
        g = cv2.perspectiveTransform(r.center.reshape(1, 1, 2), Hinv).ravel() / PITCH_MM
        gi = np.round(g).astype(int)
        fits = (np.all(np.isfinite(g)) and np.max(np.abs(g - gi)) < GROW_TOL and tuple(gi) not in taken
                and np.ptp(np.array(list(taken) + [tuple(gi)]), axis=0).max() <= 2)
        if fits:
            center, center_rel = r, gi
            break
    return coord, rolls, center, center_rel


def find_faces(stickers):
    """Group stickers into faces. Returns (faces, unused_stickers)."""
    squares = [s for s in stickers if not s.round]
    rounds = [s for s in stickers if s.round]
    links = link_stickers(squares)
    free = set(range(len(squares)))
    free_rounds = list(rounds)
    faces = []

    # Seeds: directly adjacent pairs, biggest (most reliable) stickers first.
    seeds = sorted({(min(i, j), max(i, j)) for i in links for j, c in links[i] if c == 1},
                   key=lambda p: -(squares[p[0]].area + squares[p[1]].area))
    for i, j in seeds:
        if i not in free or j not in free:
            continue
        grown = grow_face(i, j, squares, free_rounds, free)
        if grown is None:
            continue
        coord, rolls, center, center_rel = grown
        shift, resolved = resolve_offset(coord, rolls, squares, center_rel)
        if shift is None and center is not None:          # center didn't fit: drop it
            center, center_rel = None, None
            shift, resolved = resolve_offset(coord, rolls, squares, None)
        if shift is None:
            continue
        face = Face(resolved=resolved)
        for k, c in coord.items():
            col, row = c + shift
            face.members.append(FaceSticker(squares[k], int(row), int(col),
                                            aligned_corners(squares[k].quad, rolls[k])))
        if center is not None:
            face.members.append(FaceSticker(center, 1, 1, None))
        entries = [(MODEL_CORNERS + sticker_center_mm(m.row, m.col), m.corners)
                   for m in face.members if m.corners is not None]
        if center is not None:
            entries.append((np.zeros((1, 2)), center.center.reshape(1, 2)))
        face.H, face.reproj_px = fit_homography(entries)
        if face.H is None or not plausible(face):
            continue
        faces.append(face)
        free -= set(coord)
        if center is not None:
            free_rounds.remove(center)

    used = {id(m.sticker) for f in faces for m in f.members}
    faces = drop_overlaps(faces, used)
    unused = [s for s in stickers if id(s) not in used]
    return faces, unused


def face_outline(face):
    h = CUBE_MM / 2
    return project(face.H, [[-h, -h], [h, -h], [h, h], [-h, h]]).astype(np.float32)


def plausible(face):
    """Reject fits that are degenerate or don't match the stickers they came from."""
    out = face_outline(face)
    if not np.all(np.isfinite(out)) or not cv2.isContourConvex(out.reshape(-1, 1, 2)):
        return False
    squares = [m.sticker for m in face.members if m.corners is not None]
    if not squares:
        return False
    mean_area = np.mean([cv2.contourArea(m.sticker.quad.astype(np.float32)) for m in face.members
                         if m.corners is not None])
    expected = mean_area * (CUBE_MM / DETECTED_MM) ** 2
    ratio = cv2.contourArea(out) / expected
    side = np.sqrt(mean_area)
    return 0.45 < ratio < 2.2 and face.reproj_px < 0.2 * side


def drop_overlaps(faces, used):
    """Faces can't overlap in the image; keep the better-supported one."""
    faces = sorted(faces, key=lambda f: (-len(f.members), f.reproj_px))
    kept, outlines = [], []
    for f in faces:
        o = face_outline(f)
        clash = False
        for ko in outlines:
            inter, _ = cv2.intersectConvexConvex(o, ko)
            if inter > 0.25 * min(cv2.contourArea(o), cv2.contourArea(ko)):
                clash = True
                break
        if clash:
            for m in f.members:
                used.discard(id(m.sticker))
        else:
            kept.append(f)
            outlines.append(o)
    return kept


# ---------------------------------------------------------------- drawing

def project(H, pts):
    return cv2.perspectiveTransform(np.asarray(pts, np.float64).reshape(-1, 1, 2), H).reshape(-1, 2)


def draw_faces(img, faces, labels=True, grid=False):
    """Row/column label on each placed sticker (amber if the face's rows/columns aren't pinned
    down yet); optionally the fitted 3x3 grid as a thin debug overlay."""
    half = CUBE_MM / 2
    lines = [-half, -half + PITCH_MM, half - PITCH_MM, half]
    for face in faces:
        if grid:
            col = GRID if face.resolved else UNRESOLVED
            for t in lines:
                for a, b in (((t, -half), (t, half)), ((-half, t), (half, t))):
                    p = np.round(project(face.H, [a, b]) * 16).astype(np.int32)   # 4-bit subpixel
                    cv2.line(img, tuple(p[0]), tuple(p[1]), col, 1, cv2.LINE_AA, shift=4)
        if labels:
            text_col = (255, 255, 255) if face.resolved else UNRESOLVED
            for m in face.members:
                c = project(face.H, [sticker_center_mm(m.row, m.col)])[0].astype(int)
                cv2.putText(img, f"{m.row}{m.col}", (c[0] - 9, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(img, f"{m.row}{m.col}", (c[0] - 9, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, text_col, 1, cv2.LINE_AA)
    return img
