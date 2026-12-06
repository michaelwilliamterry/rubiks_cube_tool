"""Step 2c: which face is which, and how each one is rotated.

Identity: a face's center color names it (white center = U, and so on).

Rotation: the 3x3 grid that faces.py fits to a face has an arbitrary "up". Two faces seen
together meet along a real cube edge, so their fitted outlines share a side. On the cube,
face X's neighbour Y always sits on a known side of X's net orientation (cube.NEIGHBORS), so
seeing Y on observed side s of X fixes X's rotation. A face that shares an edge with a named,
oriented face can also be named without seeing its center. A face seen alone stays unoriented
(its rotation is settled later by matching against the known cube state).

Faces are viewed from outside the cube, the same handedness as the net, so only rotations
(never mirror images) are involved.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from . import cube
from .faces import CUBE_MM, MODEL_CORNERS, PITCH_MM, UNRESOLVED, project, sticker_center_mm

EDGE_MATCH = 0.3      # shared side: mean endpoint distance / side length below this


@dataclass
class Oriented:
    face: object              # faces.Face
    letter: str | None = None # U R F D L B
    rot: int | None = None    # observed = canonical rotated clockwise this many quarter turns
    conflict: bool = False    # rotation votes disagreed


def rot_cw(row, col, k):
    """Rotate a 3x3 cell clockwise k quarter turns."""
    for _ in range(k % 4):
        row, col = col, 2 - row
    return row, col


def to_canonical(row, col, rot):
    return rot_cw(row, col, -rot)


def side_segments(face):
    """Projected outline sides of a face: top, right, bottom, left (each a 2x2 array)."""
    h = CUBE_MM / 2
    c = project(face.H, [[-h, -h], [h, -h], [h, h], [-h, h]])
    return [np.array([c[i], c[(i + 1) % 4]]) for i in range(4)]


def shared_edge(fa, fb):
    """(side of fa, side of fb, score) for the outline sides the two faces share, or None."""
    sa, sb = side_segments(fa), side_segments(fb)
    best = None
    for i, a in enumerate(sa):
        for j, b in enumerate(sb):
            L = (np.linalg.norm(a[1] - a[0]) + np.linalg.norm(b[1] - b[0])) / 2
            # Shared sides run in opposite directions around the two faces' outlines,
            # but allow either pairing of endpoints.
            d = min(np.linalg.norm(a - b[::-1], axis=1).mean(), np.linalg.norm(a - b, axis=1).mean()) / L
            if best is None or d < best[2]:
                best = (i, j, d)
    return best if best and best[2] < EDGE_MATCH else None


def center_letter(face):
    for m in face.members:
        if m.row == 1 and m.col == 1 and m.sticker.round:
            return cube.COLOR_FACE.get(m.sticker.color)
    return None


def orient_faces(faces):
    """Name and orient every face that can be. Returns a list of Oriented (same order)."""
    out = [Oriented(f, center_letter(f) if f.resolved else None) for f in faces]
    # The same center color twice means a misread; don't trust either.
    letters = [o.letter for o in out if o.letter]
    for o in out:
        if o.letter and letters.count(o.letter) > 1:
            o.letter = None

    edges = []
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            if out[i].face.resolved and out[j].face.resolved:
                e = shared_edge(out[i].face, out[j].face)
                if e:
                    edges.append((i, j, e[0], e[1]))

    votes = {i: [] for i in range(len(out))}
    changed = True
    while changed:                      # propagate names/rotations across shared edges
        changed = False
        for i, j, si, sj in edges:
            for a, b, sa, sb in ((i, j, si, sj), (j, i, sj, si)):
                A, B = out[a], out[b]
                if A.letter and B.letter:
                    if B.letter not in cube.NEIGHBORS[A.letter]:
                        continue                # e.g. opposite colors: a misread center
                    canon = cube.NEIGHBORS[A.letter].index(B.letter)
                    r = (sa - canon) % 4
                    if (b, r) not in [(x, v) for x, v in votes[a]]:
                        votes[a].append((b, r))
                        changed = True
                elif A.letter and A.rot is not None and not B.letter:
                    # Name B from A: B is whatever face lies on that side of A.
                    canon = (sa - A.rot) % 4
                    name = cube.NEIGHBORS[A.letter][canon]
                    if name not in [o.letter for o in out]:
                        B.letter = name
                        changed = True
        for k, o in enumerate(out):
            if votes[k]:
                rs = [r for _, r in votes[k]]
                best = max(set(rs), key=rs.count)
                o.conflict = len(set(rs)) > 1
                if o.rot != best:
                    o.rot = best
                    changed = True
    return out


def orient_by_state(oriented, known_color, min_score=3, margin=2):
    """Rotate named faces that were seen alone by matching their stickers against already
    known facelets. known_color(i) -> color or None. Needs a clear winner among the four
    rotations (a symmetric pattern can leave it ambiguous; then the face stays unoriented)."""
    for o in oriented:
        if o.letter is None or o.rot is not None or not o.face.resolved:
            continue
        scores = []
        for r in range(4):
            score = 0
            for m in o.face.members:
                if m.row == 1 and m.col == 1:
                    continue
                k = known_color(cube.facelet(o.letter, *to_canonical(m.row, m.col, r)))
                if k is not None:
                    score += 1 if k == m.sticker.color else -1
            scores.append(score)
        order = np.argsort(scores)[::-1]
        if scores[order[0]] >= min_score and scores[order[0]] - scores[order[1]] >= margin:
            o.rot = int(order[0])
    return oriented


def canonical_corners(o):
    """Image positions of the face's outline corners in canonical order (net TL, TR, BR, BL)."""
    h = CUBE_MM / 2
    obs = project(o.face.H, [[-h, -h], [h, -h], [h, h], [-h, h]])   # observed TL, TR, BR, BL
    return np.array([obs[(k + o.rot) % 4] for k in range(4)])


class RotationMemory:
    """Carries each face's rotation from frame to frame.

    faces.py picks an arbitrary "up" for a face every frame, but the cube doesn't spin far
    in a frame or two. So if a face was oriented recently, a lone view of it can be oriented
    by asking which of the four rotations puts its canonical corners closest to where they
    were last seen. Turning a different layer doesn't move this face's outline, so this keeps
    working while you make moves."""

    def __init__(self, max_age=1.5, max_shift=0.35, margin=0.3):
        self.seen = {}               # letter -> (canonical corners (4, 2), time)
        # letter -> (face homography, rotation, time last really seen). While a face is out of
        # view its homography is moved along with the faces that are in view (dead reckoning).
        self.grid = {}
        self.anchored = False        # this frame's cube motion was measured from visible faces
        self.max_age, self.max_shift, self.margin = max_age, max_shift, margin

    def apply(self, oriented, now):
        """Orient lone faces from memory, then remember every oriented face."""
        for o in oriented:
            if o.letter is None or o.rot is not None or not o.face.resolved:
                continue
            prev = self.seen.get(o.letter)
            if prev is None or now - prev[1] > self.max_age:
                continue
            size = np.linalg.norm(prev[0][0] - prev[0][2])          # diagonal, px
            dists = []
            for r in range(4):
                o.rot = r
                dists.append(np.linalg.norm(canonical_corners(o) - prev[0], axis=1).mean())
            o.rot = None
            order = np.argsort(dists)
            best, second = dists[order[0]], dists[order[1]]
            if best < self.max_shift * size and second - best > self.margin * size:
                o.rot = int(order[0])
        self._track_hidden(oriented, now)
        for o in oriented:
            if o.letter is not None and o.rot is not None:
                self.seen[o.letter] = (canonical_corners(o), now)
                self.grid[o.letter] = (o.face.H, o.rot, now)
        return oriented

    def name_unnamed(self, oriented, now, fits, max_age=1.5):
        """Name faces whose center wasn't recognised (a thumb over it) by where faces were
        last seen: a face out of view whose remembered grid (moved with the cube, see
        _track_hidden) lines up with this face's outline under one rotation, clearly better
        than any other face or rotation. fits(o, letter, rot) must also accept the colors,
        which catches a different face swung into the same place. Geometry picks the
        placement, so the colors aren't used to choose it (no circular confirmation)."""
        in_view = {o.letter for o in oriented if o.letter is not None}
        for o in oriented:
            if o.letter is not None or not o.face.resolved or o.face.H is None:
                continue
            h = CUBE_MM / 2
            obs = project(o.face.H, [[-h, -h], [h, -h], [h, h], [-h, h]])
            size = np.linalg.norm(obs[0] - obs[2])
            cands = []
            for letter, (H, rot, t) in self.grid.items():
                if letter in in_view or H is None or now - t > max_age:
                    continue
                prev = project(H, [[-h, -h], [h, -h], [h, h], [-h, h]])
                prev = np.array([prev[(k + rot) % 4] for k in range(4)])     # canonical order
                for r in range(4):
                    cur = np.array([obs[(k + r) % 4] for k in range(4)])
                    cands.append((np.linalg.norm(cur - prev, axis=1).mean() / size, letter, r))
            if not cands:
                continue
            cands.sort()
            best = cands[0]
            second = cands[1][0] if len(cands) > 1 else np.inf
            if best[0] < self.max_shift and second - best[0] > self.margin and fits(o, best[1], best[2]):
                o.letter, o.rot = best[1], best[2]
                in_view.add(best[1])
        return oriented

    def _track_hidden(self, oriented, now, max_gap=0.15, max_spread=0.25):
        """Measure how the cube moved since the last frame from faces visible in both, and
        move the remembered grids of faces that are out of view by the same amount. If no
        visible face anchors the motion, or the faces disagree (the cube is rotating rather
        than sliding), hidden grids can't be trusted this frame."""
        shifts, pitch = [], None
        for o in oriented:
            if o.letter is None or o.rot is None:
                continue
            prev = self.seen.get(o.letter)
            if prev is None or now - prev[1] > max_gap:
                continue
            d = canonical_corners(o) - prev[0]                  # (4, 2) corner displacements
            shifts.append(d)
            pitch = np.linalg.norm(project(o.face.H, [[0, 0]])[0] - project(o.face.H, [[PITCH_MM, 0]])[0])
        self.anchored = False
        if not shifts:
            return
        all_d = np.vstack(shifts)
        move = np.median(all_d, axis=0)
        if np.max(np.linalg.norm(all_d - move, axis=1)) > max_spread * pitch:
            return                                              # rotating, not sliding
        self.anchored = True
        T = np.array([[1, 0, move[0]], [0, 1, move[1]], [0, 0, 1]], np.float64)
        visible = {o.letter for o in oriented if o.letter is not None}
        for letter, (H, rot, t) in list(self.grid.items()):
            if letter not in visible and H is not None:
                self.grid[letter] = (T @ H, rot, t)

    def stray_observations(self, stray, oriented, now, max_age=0.2, tol=0.3):
        """Place loose stickers (not part of any face this frame) on the grid of a face that
        was oriented within max_age seconds but is missing this frame -- e.g. a hand covers
        part of it, so its remaining stickers no longer form a face. Its remembered grid has
        been moved along with the visible faces (see _track_hidden); only when that motion
        was measured this frame, a sticker within tol (in sticker pitches) of a cell, about
        the size of a sticker there, is taken as that cell, and a face needs at least two such
        stickers. Returns (facelet, color, confidence) observations; the tracker uses them
        only to confirm the expected move."""
        if not self.anchored:
            return []                 # can't tell where hidden faces are now
        visible = {o.letter for o in oriented if o.letter is not None}
        squares = [st for st in stray if not st.round and st.color is not None]
        if not squares:
            return []
        centers = np.array([st.center for st in squares], np.float64).reshape(-1, 1, 2)
        obs, used = [], set()
        for letter, (H, rot, t) in self.grid.items():
            if letter in visible or now - t > max_age or H is None:
                continue
            g = cv2.perspectiveTransform(centers, np.linalg.inv(H)).reshape(-1, 2) / PITCH_MM + 1
            face_obs, face_used = [], []
            for n, st in enumerate(squares):
                if n in used or not np.all(np.isfinite(g[n])):
                    continue
                col, row = np.round(g[n]).astype(int)
                if not (0 <= row <= 2 and 0 <= col <= 2) or (row, col) == (1, 1):
                    continue
                if np.max(np.abs(g[n] - (col, row))) > tol:
                    continue
                cell = project(H, MODEL_CORNERS + sticker_center_mm(row, col)).astype(np.float32)
                ratio = st.area / max(cv2.contourArea(cell), 1.0)
                if not 0.4 < ratio < 2.5:
                    continue
                face_used.append(n)
                face_obs.append((cube.facelet(letter, *to_canonical(row, col, rot)), st.color, st.confidence))
            if len(face_obs) >= 2:            # one lone match could be a coincidence
                used.update(face_used)
                obs.extend(face_obs)
        return obs

    def clear(self):
        self.seen.clear()
        self.grid.clear()


def lone_groups(oriented):
    """Named faces whose rotation is still unknown: (letter, [(row, col, color, confidence)])
    in their observed frame, for the tracker to try under all four rotations."""
    groups = []
    for o in oriented:
        if o.letter is None or o.rot is not None or not o.face.resolved:
            continue
        groups.append((o.letter, [(m.row, m.col, m.sticker.color, m.sticker.confidence)
                                  for m in o.face.members if (m.row, m.col) != (1, 1)]))
    return groups


def observations(oriented):
    """(facelet index, color, confidence) for every sticker on a named, oriented face."""
    obs = []
    for o in oriented:
        if o.letter is None or o.rot is None:
            continue
        for m in o.face.members:
            r, c = to_canonical(m.row, m.col, o.rot)
            obs.append((cube.facelet(o.letter, r, c), m.sticker.color, m.sticker.confidence))
    return obs


def draw_oriented(img, oriented):
    """Label stickers with their position in the net (row/col) and centers with the face's
    color name. Faces not yet oriented keep their observed labels in amber."""
    for o in oriented:
        done = o.letter is not None and o.rot is not None
        col = (255, 255, 255) if done else UNRESOLVED
        for m in o.face.members:
            c = project(o.face.H, [sticker_center_mm(m.row, m.col)])[0].astype(int)
            if m.row == 1 and m.col == 1 and o.letter:
                text, scale, th = cube.CENTER_COLOR[o.letter], 0.6, 2
            elif done:
                r, cc = to_canonical(m.row, m.col, o.rot)
                text, scale, th = f"{r}{cc}", 0.45, 1
            else:
                text, scale, th = f"{m.row}{m.col}", 0.45, 1
            (tw, tht), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, th)
            org = (c[0] - tw // 2, c[1] + tht // 2)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 2, cv2.LINE_AA)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)
    return img
