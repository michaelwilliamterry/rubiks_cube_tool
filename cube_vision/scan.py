"""Step 2d: persistent cube state built up while scanning (phase 1: no moves assumed).

Every frame, each sticker on a named, oriented face votes for the color it was read as,
weighted by the classifier's confidence. A facelet becomes *known* once it has enough votes
and one color clearly dominates, so a single misread (glare, shadow) doesn't stick. Votes
persist when a face turns out of view; nothing is forgotten until reset().

When all 54 are known, legality() checks that it is a cube that can actually exist: nine of
each color, only real pieces, and the three hidden invariants (corner twist, edge flip,
permutation parity). Then the app moves on to phase 2 (tracking moves, step 2e).
"""

import numpy as np

from . import cube

MIN_WEIGHT = 2.0       # total vote weight before a facelet can count as known (~3-5 frames)
MIN_SHARE = 0.7        # the leading color's share of the votes


def vote_weight(confidence):
    return 0.3 + 0.7 * float(np.clip(confidence, 0, 1))


class ScanState:
    def __init__(self):
        self.reset()

    def reset(self):
        self.votes = [dict() for _ in range(54)]
        for f in cube.FACES:                     # centers are fixed by definition
            self.votes[cube.facelet(f, 1, 1)] = {cube.CENTER_COLOR[f]: 1e9}

    def add(self, observations):
        """observations: (facelet, color, confidence) from one frame."""
        for i, color, conf in observations:
            if i % 9 == 4 or color is None:
                continue
            self.votes[i][color] = self.votes[i].get(color, 0.0) + vote_weight(conf)

    def leader(self, i):
        """(color, share, total weight) of the leading vote, or (None, 0, 0)."""
        v = self.votes[i]
        if not v:
            return None, 0.0, 0.0
        total = sum(v.values())
        color = max(v, key=v.get)
        return color, v[color] / total, total

    def color(self, i):
        """Known color of facelet i, or None."""
        c, share, total = self.leader(i)
        return c if total >= MIN_WEIGHT and share >= MIN_SHARE else None

    def tentative(self, i):
        """Leading color of a facelet that has votes but isn't known yet, else None."""
        return None if self.color(i) else self.leader(i)[0]

    def colors(self):
        return {i: self.color(i) for i in range(54) if self.color(i)}

    def known_count(self):
        return sum(self.color(i) is not None for i in range(54))

    def complete(self):
        return self.known_count() == 54

    def net_state(self):
        """(known, pending) dicts face -> 9 colors (None where absent), for net.draw_net."""
        known = {f: [self.color(9 * k + j) for j in range(9)] for k, f in enumerate(cube.FACES)}
        pending = {f: [self.tentative(9 * k + j) for j in range(9)] for k, f in enumerate(cube.FACES)}
        return known, pending

    def next_face(self):
        """Color name of the face with the most unknown stickers (None when complete)."""
        best, n_best = None, 0
        for k, f in enumerate(cube.FACES):
            n = sum(self.color(9 * k + j) is None for j in range(9))
            if n > n_best:
                best, n_best = f, n
        return cube.CENTER_COLOR[best] if best else None

    def facelet_string(self):
        """kociemba input (e.g. 'UUUUUUUUURRR...'), or None if not complete."""
        if not self.complete():
            return None
        return "".join(cube.COLOR_FACE[self.color(i)] for i in range(54))


# ---------------------------------------------------------------- legality

def legality(colors):
    """Problems with a complete coloring (dict facelet -> color); empty list = legal cube."""
    problems = []
    counts = {c: 0 for c in cube.COLOR_FACE}
    for c in colors.values():
        counts[c] += 1
    off = {c: n for c, n in counts.items() if n != 9}
    if off:
        problems.append("color counts: " + ", ".join(f"{n} {c}" for c, n in off.items()))
        return problems

    face_of = {i: cube.COLOR_FACE[colors[i]] for i in range(54)}

    # Corners: which corner piece sits in each slot, and how it is twisted.
    corner_faces = [tuple(cube.FACES[i // 9] for i in c) for c in cube.CORNERS]
    perm_c, twist = [], 0
    for slot in cube.CORNERS:
        faces = tuple(face_of[i] for i in slot)
        match = [k for k, cf in enumerate(corner_faces) if set(cf) == set(faces)]
        if not match:
            problems.append(f"impossible corner {'/'.join(cube.CENTER_COLOR[f] for f in faces)}")
            continue
        perm_c.append(match[0])
        ud = [n for n, f in enumerate(faces) if f in "UD"]
        twist += ud[0] if ud else 0
    # Edges: which edge piece sits in each slot, and whether it is flipped.
    edge_faces = [tuple(cube.FACES[i // 9] for i in e) for e in cube.EDGES]
    perm_e, flip = [], 0
    for slot in cube.EDGES:
        faces = tuple(face_of[i] for i in slot)
        match = [k for k, ef in enumerate(edge_faces) if set(ef) == set(faces)]
        if not match:
            problems.append(f"impossible edge {'/'.join(cube.CENTER_COLOR[f] for f in faces)}")
            continue
        perm_e.append(match[0])
        ref = edge_faces[match[0]][0]           # the piece's U/D (or F/B) color
        flip += 0 if faces[0] == ref else 1
    if problems:
        return problems
    if len(set(perm_c)) != 8:
        problems.append("a corner piece appears twice")
    if len(set(perm_e)) != 12:
        problems.append("an edge piece appears twice")
    if problems:
        return problems
    if twist % 3:
        problems.append("one corner is twisted (corner orientation sum not divisible by 3)")
    if flip % 2:
        problems.append("one edge is flipped (edge orientation parity odd)")
    if parity(perm_c) != parity(perm_e):
        problems.append("two pieces are swapped (permutation parity mismatch)")
    return problems


def parity(perm):
    perm, seen, swaps = list(perm), set(), 0
    for i in range(len(perm)):
        j, n = i, 0
        while j not in seen:
            seen.add(j)
            j = perm[j]
            n += 1
        swaps += max(n - 1, 0)
    return swaps % 2
