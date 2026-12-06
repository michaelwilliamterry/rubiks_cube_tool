"""Step 2e: after a complete scan, detect each move from what the camera sees.

Assumption (user decision): exactly one face turn happens between clear views. The tutor
shows one move at a time and waits for it, so this is the normal case, and it keeps the
search tiny (18 candidates) so chance fits are rare and one face's worth of stickers is
enough evidence.

Each frame's observations are compared with the current state. If they agree, nothing
happened. If they don't, each of the 18 turns is applied and scored against what is visible.
Turns that explain the view *better than the current state* get a vote. A turn is committed
once it has STABLE_FRAMES votes. Votes persist across frames that don't show the changed
stickers (looking at an unaffected face is no evidence either way); a frame removes only the
candidates it contradicts.

Guards against wrong commits (one wrong commit makes the next view mismatch, and errors
snowball):
  - A misread sticker is excused only with plenty of evidence: exact fit below 12 stickers
    or when a face's rotation is unknown (it gets four tries); 1 misread for 12-23; 2 for 24+.
  - If the visible stickers can't tell turns apart (e.g. the hidden back face turned), all of
    them are kept as hypotheses and later views prune the wrong ones.
  - Repair: if no single turn explains the view, try one turn from the state before the last
    commit, which fixes a misdetected move. undo() reverts manually.

Expected move (while guiding a solve): the move the user was just told to make is tested on
its own first, before the minimum-evidence gate. One candidate is ~18x less likely than "any
of 18" to fit by chance, so partial views are enough: >= EXPECTED_MIN_OBS stickers, at least
EXPECTED_SUPPORT more of them agreeing with the moved state than with the current one (i.e.
changed stickers seen in their new colors), no contradiction (one misread excused from 8
stickers up), and EXPECTED_FRAMES votes. If only rotation-unknown faces are in view, it needs
one more supporting sticker and an exact fit. Extra observations (stray stickers placed with a
face's last known position) count here only. Anything else goes through the strict path; if
the expected move was confirmed wrongly, later views contradict it and repair replaces it.
"""

import json
from collections import deque
from pathlib import Path

import numpy as np

from . import cube
from .orient import rot_cw

COLORS = list(cube.COLOR_FACE)                 # white, yellow, green, blue, red, orange
CIDX = {c: k for k, c in enumerate(COLORS)}
PERMS = np.array([cube.MOVES[m] for m in cube.MOVE_NAMES], np.int16)   # (18, 54)

MIN_OBS = 6            # one face (8 non-center stickers) is enough to detect a move
MIN_CONF = 0.25        # ignore observations the classifier is unsure about
STABLE_FRAMES = 3      # votes a turn needs before it is committed
EXPECTED_FRAMES = 2    # ...when it is the move the user was told to make
EXPECTED_MIN_OBS = 3   # stickers needed to confirm the expected move
EXPECTED_SUPPORT = 2   # changed stickers that must show their new colors
VOTE_TTL = 90          # frames a vote survives without new support (~6 s)
MAX_HYPOTHESES = 18


def to_array(state):
    return np.array([CIDX[c] for c in state], np.int8)


def to_state(arr):
    return tuple(COLORS[k] for k in arr)


class Tracker:
    def __init__(self, state, history=()):
        self.hyps = [(to_array(state), list(history))]   # (state array, move history)
        self.votes = {}                 # state bytes -> [votes, state, history, repaired, last frame]
        self.past = deque(maxlen=8)     # hypothesis sets before each commit (repair / undo)
        self.frame = 0
        self.last_event = None
        self.unexplained = 0            # consecutive frames nothing could explain

    # ------------------------------------------------------------ queries
    @property
    def state(self):
        return to_state(self.hyps[0][0])

    @property
    def history(self):
        return self.hyps[0][1]

    def ambiguous(self):
        return len(self.hyps) > 1

    def uncertain_facelets(self):
        """Facelets on which the current hypotheses disagree."""
        if len(self.hyps) < 2:
            return set()
        A = np.stack([h[0] for h in self.hyps])
        return set(np.nonzero((A != A[0]).any(axis=0))[0].tolist())

    def face_to_show(self, in_view=()):
        """Color name of the face that would best tell the hypotheses apart, preferring
        faces that aren't in view already."""
        u = self.uncertain_facelets()
        if not u:
            return None
        counts = {f: sum(1 for i in u if i // 9 == k) for k, f in enumerate(cube.FACES)}
        options = {f: n for f, n in counts.items() if n and f not in in_view} or counts
        return cube.CENTER_COLOR[max(options, key=options.get)]

    # ------------------------------------------------------------ evidence
    @staticmethod
    def _prep(observations, lone=()):
        """Evidence as groups: (list of candidate index arrays, color array). Oriented
        stickers form one group with a single placement; a lone face (rotation unknown) is
        a group with four placements, one per rotation. Returns (groups, n stickers,
        n stickers with known positions)."""
        groups, n = [], 0
        obs = [(i, CIDX[c]) for i, c, w in observations if c in CIDX and w >= MIN_CONF and i % 9 != 4]
        if obs:
            groups.append(([np.array([o[0] for o in obs])], np.array([o[1] for o in obs], np.int8)))
            n += len(obs)
        n_known = n
        for letter, cells in lone:
            cells = [(r, c, CIDX[col]) for r, c, col, w in cells if col in CIDX and w >= MIN_CONF]
            if not cells:
                continue
            options = [np.array([cube.facelet(letter, *rot_cw(r, c, -k)) for r, c, _ in cells])
                       for k in range(4)]
            groups.append((options, np.array([x[2] for x in cells], np.int8)))
            n += len(cells)
        return groups, n, n_known

    @staticmethod
    def _mismatches(states, groups):
        """Observed stickers each candidate state gets wrong (a lone face counts under
        whichever rotation fits that state best)."""
        total = np.zeros(len(states), np.int32)
        for options, col in groups:
            total += np.min([(states[:, idx] != col).sum(axis=1) for idx in options], axis=0)
        return total

    def _candidates(self, bases, groups, cur, tol):
        """Single turns from the base hypotheses that fit the view within tol and better
        than the current state (cur mismatches). Keeps only the best-fitting ones."""
        best, found = None, []
        for arr, h in bases:
            C = arr[PERMS]                                   # (18, 54): every single turn
            m = self._mismatches(C, groups)
            lo = int(m.min())
            if lo > tol or lo >= cur or (best is not None and lo > best):
                continue
            if best is None or lo < best:
                best, found = lo, []
            for k in np.nonzero(m == lo)[0]:
                found.append((C[k], h + [cube.MOVE_NAMES[k]]))
        return found

    # ------------------------------------------------------------ update
    def update(self, observations, lone=(), expected=None, extra=()):
        """Feed one frame: oriented observations (facelet, color, confidence) plus lone
        faces (letter, [(row, col, color, confidence)]), optionally the move the user is
        expected to make next, and extra observations that may only confirm that move.
        Returns a short status string."""
        self.frame += 1
        groups, n, n_known = self._prep(observations, lone)
        if expected is not None:
            result = self._check_expected(expected, observations, lone, extra)
            if result:
                return result
        if n < MIN_OBS:
            return "waiting"
        excuse = max(1, int(0.08 * n))                   # misreads tolerated for "nothing moved"
        tol = 0 if (n_known == 0 or n < 12) else (1 if n < 24 else 2)   # ...and for a move

        self._prune_votes(groups, excuse)
        H = np.stack([h[0] for h in self.hyps])
        mm = self._mismatches(H, groups)
        cur = int(mm.min())
        if cur == 0:
            return self._consistent(mm, excuse)


        found = self._candidates(self.hyps, groups, cur, tol)
        repaired = False
        if not found and self.past:
            # Maybe the last commit was wrong: one turn from the state before it.
            found = self._candidates(self.past[-1], groups, cur, tol)
            repaired = bool(found)
        if not found:
            if cur <= excuse:
                return self._consistent(mm, excuse)          # a misread, not a move
            self.unexplained += 1
            return "unexplained"
        self.unexplained = 0

        for c, h in found:
            k = c.tobytes()
            v = self.votes.setdefault(k, [0, c, h, repaired, self.frame])
            v[0] += 1
            v[4] = self.frame
        top = max(v[0] for v in self.votes.values())
        if top < STABLE_FRAMES:
            return "settling"
        return self._commit([v for v in self.votes.values() if v[0] == top])

    def _check_expected(self, expected, observations, lone, extra):
        """Partial-evidence test of the one move the user was told to make. Returns a status
        ("moved" or "settling") if this frame supports it, else None."""
        groups, n, n_known = self._prep(list(observations) + list(extra), lone)
        if n < EXPECTED_MIN_OBS:
            return None
        # Small views are below the main path's evidence gate, so drop votes this view
        # contradicts here (a different move can match the planned one on a few stickers).
        self._prune_votes(groups, 1 if n >= 8 else 0)
        k = cube.MOVE_NAMES.index(expected)
        H = np.stack([h[0] for h in self.hyps])
        E = H[:, PERMS[k]]
        before = self._mismatches(H, groups)
        after = self._mismatches(E, groups)
        support = before - after                       # changed stickers seen in new colors
        allow = 1 if n >= 8 else 0
        # Fuller views (>= MIN_OBS) behave as before: one changed sticker in its new color is
        # enough (a turn can change just one visible color when the others happen to match).
        # Partial views need EXPECTED_SUPPORT, plus one when no face's rotation is known.
        need = (1 if n >= MIN_OBS else EXPECTED_SUPPORT) + (1 if n_known == 0 else 0)
        if n_known == 0:
            allow = 0
        ok = (after <= allow) & (support >= need)
        if not ok.any():
            return None
        j = int(np.argmax(np.where(ok, support, -1)))
        key = E[j].tobytes()
        v = self.votes.setdefault(key, [0, E[j], self.hyps[j][1] + [expected], False, self.frame])
        v[0] += 1
        v[4] = self.frame
        if v[0] >= EXPECTED_FRAMES:
            self.unexplained = 0
            return self._commit([v])
        return "settling"

    def _prune_votes(self, groups, excuse):
        """Drop candidates this frame contradicts, and stale ones; keep the rest."""
        if not self.votes:
            return
        keys = list(self.votes)
        S = np.stack([self.votes[k][1] for k in keys])
        bad = self._mismatches(S, groups) > excuse
        for k, b in zip(keys, bad):
            if b or self.frame - self.votes[k][4] > VOTE_TTL:
                del self.votes[k]

    def _commit(self, chosen):
        repaired = chosen[0][3]
        if repaired:
            base = self.past.pop()          # discard the wrong detection
        else:
            base = self.hyps
        self.past.append(base)
        before = len(base[0][1])
        self.hyps = sorted([(v[1], v[2]) for v in chosen], key=lambda ch: len(ch[1]))[:MAX_HYPOTHESES]
        self.last_event = self.hyps[0][1][before:]
        self.votes = {}
        return "repaired" if repaired else "moved"

    def _consistent(self, mm, excuse):
        """The view agrees with at least one hypothesis: drop the ones it contradicts."""
        self.hyps = [h for h, m in zip(self.hyps, mm) if m <= excuse]
        self.unexplained = 0
        return "consistent"

    def undo(self):
        """Revert the last detection. Returns False if there is nothing to undo."""
        if not self.past:
            return False
        self.hyps = self.past.pop()
        self.votes, self.unexplained = {}, 0
        return True

    # ------------------------------------------------------------ persistence
    def save(self, path):
        Path(path).write_text(json.dumps({
            "facelets": "".join(cube.COLOR_FACE[c] for c in self.state),
            "history": self.history,
        }, indent=2) + "\n")

    @classmethod
    def load(cls, path):
        d = json.loads(Path(path).read_text())
        state = tuple(cube.CENTER_COLOR[f] for f in d["facelets"])
        return cls(state, d.get("history", []))
