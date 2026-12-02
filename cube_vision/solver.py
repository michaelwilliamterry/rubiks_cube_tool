"""Step 3: solve the tracked cube and guide the user through the solution one move at a time.

Solver: the `kociemba` package (two-phase algorithm, ~20-move solutions). On this machine only
its pure-Python fallback is installed (the C extension needs MSVC build tools), so a solve
takes ~0.5-3 s; the live app runs it on a background thread.

Guide: holds the solution and the index of the next move. Each detected move is compared with
the expected one:
  - same move: advance;
  - same face, different amount (e.g. wanted R2, did R; wanted R, did R'): the step becomes
    whatever is left to do on that face (R; R2), or advances if nothing is left;
  - a different face: insert the inverse of that move first ("undo it"), then carry on.
"""

import contextlib
import io
import threading
import warnings

from . import cube

QUARTERS = {"": 1, "2": 2, "'": 3}
SUFFIX = {1: "", 2: "2", 3: "'"}


def quarter_turns(move):
    return QUARTERS[move[1:]]


def make_move(face, quarters):
    q = quarters % 4
    return face + SUFFIX[q] if q else None


def inverse(move):
    return make_move(move[0], -quarter_turns(move))


def solve(state):
    """Moves (list) that solve `state` (54 colors), or [] if it's solved."""
    if tuple(state) == cube.solved_state():
        return []
    facelets = "".join(cube.COLOR_FACE[c] for c in state)
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")              # "native version not available"
        import kociemba
        return kociemba.solve(facelets).split()


class Guide:
    """The current solution and where the user is in it."""

    def __init__(self):
        self.plan, self.index = [], 0
        self.solving = False
        self.note = ""                  # last guidance message (e.g. "undo that first")
        self._thread = None

    def start(self, state):
        """Solve `state` on a background thread (the solver is pure Python, ~1 s)."""
        self.plan, self.index, self.solving, self.note = [], 0, True, ""

        def work():
            plan = solve(state)
            self.plan, self.index, self.solving = plan, 0, False

        self._thread = threading.Thread(target=work, daemon=True)
        self._thread.start()

    @property
    def next_move(self):
        if self.solving or self.index >= len(self.plan):
            return None
        return self.plan[self.index]

    @property
    def remaining(self):
        return len(self.plan) - self.index

    def done(self, state):
        return not self.solving and tuple(state) == cube.solved_state()

    def on_move(self, move):
        """Update the plan after the tracker detected `move`."""
        exp = self.next_move
        if exp is None:
            return
        if move == exp:
            self.index += 1
            self.note = ""
        elif move[0] == exp[0]:
            left = make_move(exp[0], quarter_turns(exp) - quarter_turns(move))
            if left is None:
                self.index += 1
                self.note = ""
            else:
                self.plan[self.index] = left
                self.note = f"keep going: {left}"
        else:
            undo = inverse(move)
            self.plan.insert(self.index, undo)
            self.note = f"that was {move} - undo it first: {undo}"
