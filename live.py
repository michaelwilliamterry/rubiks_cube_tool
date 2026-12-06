"""Live cube tutor: perception, scanning, move tracking and guided solving.

Screen (design chosen from design_mockups/): a frosted capsule at the top center says what
to do ("White face" / "half turn · U2" / "1 of 6"; scan progress; "Solved"), arrows in the
turning face's color sit on the cube, and a floating cube net sits at the bottom right with
the next move drawn thin on it. Sticker detections (outlines, corner dots, row/col labels)
are drawn on the cube as before.

Phase 1, scanning: every frame votes on the colors it sees and the net keeps them (filled =
known, small inset = seen but not settled, grey = never seen; faces in view outlined). When
all 54 are known and the cube is legal, the app solves it and saves it to cube_state.json.

Phase 2, guided solving: the next move is shown; when the tracker sees it made (it can
confirm the planned move from part of a face) the top capsule flashes green and already shows the next move.
Other moves are detected too and the plan adapts. The state is saved after every move.

Keys
  d       details: off -> stats -> stats + settings and keys
  x       start a new scan (forget everything)
  l       load the last saved cube (cube_state.json) and go straight to solving
  z       undo the last detected move (if it got one wrong)
  n       work out a new solution from the current state
  m       toggle the detection mask view (white = could be a sticker)
  g       toggle the fitted face grids (debug)
  t / T   black-plastic brightness threshold - / +
  r / R   local darkness ratio - / +
  e / E   color-edge threshold - / +  (0 disables)
  SPACE   print stickers, faces and the cube state
  s       save raw + overlay snapshot to snapshots/ (and print the same)
  q / ESC quit (detection settings are saved to vision_settings.json)
"""

import json
import threading
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

import preview
from cube_vision import cube, ui
from cube_vision.faces import PITCH_MM, draw_faces, find_faces, project
from cube_vision.orient import (Oriented, RotationMemory, draw_oriented, lone_groups, observations,
                                orient_by_state, orient_faces, to_canonical)
from cube_vision.scan import ScanState, legality
from cube_vision.stickers import DetectParams, detect_stickers, draw_stickers
from cube_vision.tracker import Tracker
from cube_vision.arrows import draw_move
from cube_vision.solver import Guide

ROOT = Path(__file__).resolve().parent
VISION_FILE = ROOT / "vision_settings.json"
SNAPSHOT_DIR = ROOT / "snapshots"
STATE_FILE = ROOT / "cube_state.json"

# (attribute, step, min, max)
PARAM_KEYS = {
    ord("t"): ("dark_thresh", -5, 20, 200), ord("T"): ("dark_thresh", +5, 20, 200),
    ord("r"): ("local_ratio", -0.05, 0.3, 1.0), ord("R"): ("local_ratio", +0.05, 0.3, 1.0),
    ord("e"): ("edge_thresh", -5, 0, 300), ord("E"): ("edge_thresh", +5, 0, 300),
}


class CameraThread:
    """Reads frames continuously so detection never waits on the camera."""

    def __init__(self, cap):
        self.cap, self.frame, self.seq = cap, None, 0
        self.lock, self.running = threading.Lock(), True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame, self.seq = frame, self.seq + 1

    def latest(self):
        with self.lock:
            return self.frame, self.seq

    def stop(self):
        self.running = False
        self.thread.join(timeout=1)


def load_params():
    params = DetectParams()
    if VISION_FILE.exists():
        try:
            for k, v in json.loads(VISION_FILE.read_text()).items():
                if hasattr(params, k):
                    setattr(params, k, v)
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Could not read {VISION_FILE.name}: {exc}")
    return params


def print_stickers(stickers):
    print(f"\n{len(stickers)} stickers:")
    for s in sorted(stickers, key=lambda s: (s.center[1], s.center[0])):
        h, sat, v = s.hsv
        kind = "round" if s.round else "quad "
        print(f"  {kind} at ({s.center[0]:6.1f},{s.center[1]:6.1f}) area {s.area:6.0f}  "
              f"H{h:5.1f} S{sat:5.1f} V{v:5.1f} -> {s.color:<6} ({s.confidence:.2f})")
    print(flush=True)


def print_faces(faces):
    for n, f in enumerate(faces):
        grid = [["  .   "] * 3 for _ in range(3)]
        for m in f.members:
            grid[m.row][m.col] = f"{m.sticker.color:<6}"
        status = "rows/cols resolved" if f.resolved else "rows/cols NOT resolved"
        print(f"face {n}: {len(f.members)} stickers, {status}, fit error {f.reproj_px:.1f} px")
        for row in grid:
            print("   " + " ".join(row))
    print(flush=True)


def colors_fit(o, letter, rot, states):
    """Do the face's stickers, placed as `letter` turned `rot`, match one of `states`
    (one misread allowed from 6 stickers)?"""
    pairs = [(cube.facelet(letter, *to_canonical(m.row, m.col, rot)), m.sticker.color)
             for m in o.face.members if (m.row, m.col) != (1, 1)]
    if len(pairs) < 3:
        return False
    allow = 1 if len(pairs) >= 6 else 0
    return min(sum(st[i] != c for i, c in pairs) for st in states) <= allow


def name_from_states(o, states, letters, min_score=3, margin=3):
    """(letter, rotation) of a face whose stickers best match any of `states`, trying each of
    `letters` under all four rotations, or (None, None). Each hypothesis scores its best state
    (+1 per matching sticker, -1 per mismatch); the winner needs a clear lead over every
    other hypothesis, since a wrong one would put the arrows in the wrong place."""
    members = [m for m in o.face.members if (m.row, m.col) != (1, 1)]
    hyps, scores = [], []
    for letter in letters:
        for r in range(4):
            cells = [cube.facelet(letter, *to_canonical(m.row, m.col, r)) for m in members]
            hyps.append((letter, r))
            scores.append(max(sum(1 if st[i] == m.sticker.color else -1
                                  for i, m in zip(cells, members)) for st in states))
    order = np.argsort(scores)[::-1]
    if scores[order[0]] >= min_score and (len(order) == 1 or scores[order[0]] - scores[order[1]] >= margin):
        return hyps[order[0]]
    return None, None


def center_color(o, stickers, tol=0.45):
    """Color of a detected sticker sitting in the face's center cell (e.g. a center that a
    finger half covers, so it wasn't recognised as round), or None."""
    c = project(o.face.H, [[0.0, 0.0]])[0]
    pitch = np.linalg.norm(project(o.face.H, [[PITCH_MM, 0.0]])[0] - c)
    near = [st for st in stickers if st.color and np.linalg.norm(st.center - c) < tol * pitch]
    return near[0].color if near else None


def arrow_faces(oriented, memory, state, move, now, stickers=(), hold=0.25):
    """Faces to draw the planned move on. Display only -- nothing here feeds the tracker.
    A face with unknown rotation is rotated by matching its stickers to the known state, or
    to the state after the planned move (it may already be made). A face whose center wasn't
    recognised (a finger over it) is named the same way, limited to the color of whatever
    sits in its center cell if anything does, and never a face already in view or opposite
    one. A face that drops out for a frame or two keeps its arrows on its remembered grid,
    moved with the cube."""
    states = (state, cube.apply(state, move))
    named = {o.letter for o in oriented if o.letter is not None}
    out = []
    for o in oriented:
        if o.rot is None and o.face.resolved and o.face.H is not None:
            if o.letter is not None:
                o = Oriented(o.face, o.letter, name_from_states(o, states, [o.letter])[1])
            else:
                col = center_color(o, stickers)
                letters = [cube.COLOR_FACE[col]] if col else list(cube.FACES)
                letters = [L for L in letters if L not in named
                           and not any(cube.OPPOSITE[L] == n for n in named)]
                letter, rot = name_from_states(o, states, letters) if letters else (None, None)
                o = Oriented(o.face, letter, rot)
        out.append(o)
    visible = {o.letter for o in out if o.letter is not None}
    for letter, (H, rot, t) in memory.grid.items():
        age = now - t
        if letter in visible or H is None or age > hold or (age > 0.1 and not memory.anchored):
            continue
        out.append(Oriented(SimpleNamespace(H=H), letter, rot))
    return out


def turn_words(move):
    return {"": "clockwise", "'": "counter-clockwise", "2": "half turn"}[move[1:]]


def capsule_content(sc, tr, guide, drawn, oriented, in_view):
    """What the top capsule says: dict(icon, title, subtitle, right, accent, progress)."""
    white = ui.TEXT
    if tr is None:                                            # scanning
        n = sc.known_count()
        prog = n / 54
        if sc.complete():
            problems = legality(sc.colors())
            if problems:
                return dict(icon="dot", title="Scan doesn't add up", subtitle=problems[0],
                            right="x to rescan", accent=(255, 69, 58, 255))
            return dict(icon="check", title="Scan complete", subtitle="Working out a solution")
        if any(o.letter and o.rot is None for o in oriented):
            sub_ = "Tilt the cube so a second face shows"
        else:
            sub_ = f"Show the {sc.next_face()} face"
        return dict(icon="ring", title="Scanning", subtitle=sub_, right=f"{n} / 54",
                    progress=prog, accent=white)
    if tr.ambiguous():
        return dict(icon="dot", title=f"Show the {tr.face_to_show(in_view)} face",
                    subtitle="to tell which move was made", accent=(255, 214, 10, 255))
    if tr.unexplained > 45:
        return dict(icon="dot", title="Lost track of the cube", subtitle="Press x to scan again",
                    accent=(255, 69, 58, 255))
    if guide.solving:
        return dict(icon="ring", title="Working out a solution", progress=0.25, accent=white)
    if guide.done(tr.state):
        n = len(tr.history)
        return dict(icon="check", title="Solved", subtitle=f"{n} move{'s' if n != 1 else ''} tracked")
    m = guide.next_move
    if m is None:
        return dict(icon="dot", title="Tracking", subtitle="Press n for a new solution")
    color = cube.CENTER_COLOR[m[0]]
    accent = ui.FACE_RGB[color] + (255,)
    step = f"{guide.index + 1} of {len(guide.plan)}"
    # One fixed instruction per move: it doesn't depend on what is in view this frame.
    return dict(icon="turn_ccw" if m.endswith("'") else "turn",
                title=f"Turn the {color} face", subtitle=f"{turn_words(m)}  ·  {m}",
                right=step, accent=accent)


class SteadyCapsule:
    """Keeps the top capsule from flickering. A new planned move shows at once (that is the
    instruction changing); any other change (e.g. a momentary "show the ... face" while the
    tracker weighs two moves) must last `hold` seconds first. Live numbers (scan count,
    progress ring) update freely while the wording stays the same."""

    def __init__(self, hold=0.5):
        self.hold, self.shown, self.cand, self.since = hold, None, None, 0.0

    @staticmethod
    def _key(c):
        return (c.get("icon"), c.get("title"), c.get("subtitle"))

    def update(self, content, now):
        key = self._key(content)
        if self.shown is None or key == self._key(self.shown) or (
                content.get("icon") in ("turn", "turn_ccw") and content.get("right") != self.shown.get("right")):
            self.shown, self.cand = content, None
        elif self.cand != key:
            self.cand, self.since = key, now
        elif now - self.since >= self.hold:
            self.shown, self.cand = content, None
        return self.shown


def tracker_net(tr):
    """(known, pending) for the net: facelets the hypotheses disagree on are shown as
    unsettled insets."""
    unsure = tr.uncertain_facelets()
    st = tr.state
    known = {f: [None if 9 * k + j in unsure else st[9 * k + j] for j in range(9)]
             for k, f in enumerate(cube.FACES)}
    pending = {f: [st[9 * k + j] if 9 * k + j in unsure else None for j in range(9)]
               for k, f in enumerate(cube.FACES)}
    return known, pending


def print_scan(sc):
    known, pending = sc.net_state()
    print(f"scan: {sc.known_count()}/54 known")
    for f in "URFDLB":
        print(f"  {f}: " + " ".join((c or "?")[:3] for c in known[f]))
    if sc.complete():
        print("  facelets:", sc.facelet_string(), "| legality:", legality(sc.colors()) or "legal")
    print(flush=True)


def print_tracker(tr):
    print("tracking: facelets", "".join(cube.COLOR_FACE[c] for c in tr.state))
    print(f"  moves ({len(tr.history)}):", " ".join(tr.history) or "-")
    if tr.ambiguous():
        print(f"  {len(tr.hyps)} hypotheses; last moves:", [" ".join(h[1][-3:]) for h in tr.hyps[:8]])
    print(flush=True)


def display_scale(frame_size, margin=(0.97, 0.9)):
    """Make the process DPI-aware (so Windows doesn't stretch the window's bitmap and blur
    it) and return how much to scale the camera frame for display: the screen's DPI scale
    (2 at 200 %), limited so the window still fits on the screen."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        u = ctypes.windll.user32
        s = u.GetDpiForSystem() / 96
        sw, sh = u.GetSystemMetrics(0), u.GetSystemMetrics(1)
        s = min(s, margin[0] * sw / frame_size[0], margin[1] * sh / frame_size[1])
        return max(1.0, round(s * 4) / 4)
    except (AttributeError, OSError):
        return 1.0


def main():
    settings = preview.load_settings()
    params = load_params()
    cap = preview.open_camera(settings.get("camera_index", 1))
    preview.apply_settings(cap, settings)
    cam = CameraThread(cap)
    print(f"Camera settings: {settings}\nDetection: {asdict(params)}", flush=True)

    window = "Cube tutor"
    ui.set_scale(display_scale(frame_size=(1280, 720)))
    print(f"Display scale {ui.SCALE:g}", flush=True)
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    show_mask = False
    show_grid = False
    details = 0                         # 0 off, 1 stats, 2 stats + settings + keys
    stats, stats_t = [], 0.0            # details numbers, refreshed twice a second
    last_seq, frames, t_fps, fps, det_ms = -1, 0, time.time(), 0.0, 0.0
    flash, flash_until = "", 0.0
    stickers, frame = [], None
    sc, tr = ScanState(), None          # tr is set once the scan is complete (phase 2)
    memory = RotationMemory()           # carries face rotations across frames
    guide = Guide()                     # solution and progress through it
    check_until = 0.0                   # capsule flashes green until then (planned move confirmed)
    CHECK_SECONDS = 0.6
    steady = SteadyCapsule()             # top instruction doesn't flicker

    def say(msg, seconds=2.5):
        nonlocal flash, flash_until
        flash, flash_until = msg, time.time() + seconds
        print(msg, flush=True)

    while True:
        frame_new, seq = cam.latest()
        if frame_new is None or seq == last_seq:
            cv2.waitKey(1)
            continue
        last_seq, frame = seq, frame_new

        t0 = time.perf_counter()
        stickers, mask = detect_stickers(frame, params)
        faces, unused = find_faces(stickers)
        now = time.time()
        oriented = orient_faces(faces)
        if tr is not None:                  # name faces whose center a thumb covers
            states = [tr.state]
            if guide.next_move and not guide.solving and not tr.ambiguous():
                states.append(cube.apply(tr.state, guide.next_move))
            memory.name_unnamed(oriented, now, lambda o, L, r: colors_fit(o, L, r, states))
        oriented = memory.apply(oriented, now)
        if tr is None:
            oriented = memory.apply(orient_by_state(oriented, sc.color), now)
            sc.add(observations(oriented))
            if sc.complete() and not legality(sc.colors()):
                tr = Tracker(tuple(sc.color(i) for i in range(54)))
                tr.save(STATE_FILE)
                guide.start(tr.state)
                say(f"Scan complete and legal - solving (saved {STATE_FILE.name})", 4)
        else:
            # Faces oriented by a shared edge or carried over from recent frames give exact
            # positions; a face whose rotation is unknown is tried under all four rotations
            # (never guessed from the state that may just have changed).
            expected = None if (guide.solving or tr.ambiguous()) else guide.next_move
            # Loose stickers placed with a just-seen face's grid help confirm the planned move.
            extra = memory.stray_observations(unused, oriented, now) if expected else []
            result = tr.update(observations(oriented), lone=lone_groups(oriented),
                               expected=expected, extra=extra)
            if result in ("moved", "repaired"):
                moves = " ".join(tr.last_event)
                desc = ", ".join(cube.describe(m) for m in tr.last_event)
                fix = "corrected the last move: " if result == "repaired" else "detected "
                say(f"{fix}{moves}  ({desc})" + ("  - more than one fits" if tr.ambiguous() else ""))
                tr.save(STATE_FILE)
                if result == "repaired" or tr.ambiguous():
                    guide.start(tr.state)            # plan from scratch once things settle
                else:
                    for m in tr.last_event:
                        guide.on_move(m)
                    if expected is not None and tr.last_event == [expected]:
                        check_until = time.time() + CHECK_SECONDS
                    if guide.note:
                        say(guide.note, 4)
        det_ms = 0.9 * det_ms + 0.1 * (time.perf_counter() - t0) * 1000

        frames += 1
        if time.time() - t_fps >= 1.0:
            fps, frames, t_fps = frames / (time.time() - t_fps), 0, time.time()

        disp = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR) if show_mask else frame.copy()
        draw_stickers(disp, stickers, labels=False)          # sticker detections (camera px)
        draw_faces(disp, faces, labels=False, grid=show_grid)
        draw_oriented(disp, oriented)
        if ui.SCALE != 1:                                    # everything below: screen px
            disp = cv2.resize(disp, None, fx=ui.SCALE, fy=ui.SCALE, interpolation=cv2.INTER_LINEAR)
        in_view = {o.letter for o in oriented if o.letter and o.rot is not None}
        drawn = False
        guiding = tr is not None and not tr.ambiguous() and guide.next_move is not None
        if guiding:
            drawn = draw_move(disp, arrow_faces(oriented, memory, tr.state, guide.next_move, now,
                                                  stickers),
                              guide.next_move)
        if tr is None:
            known, pending = sc.net_state()
        else:
            known, pending = tracker_net(tr)
        ui.draw_net(disp, known, pending, highlight=in_view)
        if guiding:
            ui.draw_net_move(disp, guide.next_move)
        flash_green = max(0.0, (check_until - time.time()) / CHECK_SECONDS)   # fades out
        shown = steady.update(capsule_content(sc, tr, guide, drawn, oriented, in_view), time.time())
        path = tr is not None and not guide.solving and bool(guide.plan)
        if path:
            ui.move_path(disp, guide.plan, guide.index)
        ui.capsule(disp, **shown, flash=flash_green, below_path=path)
        if details:
            if time.time() - stats_t > 0.5 or not stats:   # re-rendering text every frame costs
                on_faces = sum(len(f.members) for f in faces)
                stats = [f"{fps:4.1f} fps  ·  {det_ms:4.1f} ms",
                         f"{len(stickers)} stickers  ·  {len(faces)} faces",
                         f"{on_faces} placed  ·  {len(unused)} stray"]
                stats_t = time.time()
            extra = None
            if details == 2:
                extra = [f"black < {params.dark_thresh}   (t / T)",
                         f"local {params.local_ratio:.2f}   (r / R)",
                         f"edge {params.edge_thresh:.0f}   (e / E)",
                         "x new scan   l load   z undo   n re-solve",
                         "m mask   g grids   space print   s snapshot   q quit"]
            ui.details(disp, stats, extra)
        else:
            ui.hint(disp, "d  details")
        if time.time() < flash_until:
            left = flash_until - time.time()
            ui.toast(disp, flash, opacity=min(1.0, left / 0.3))
        cv2.imshow(window, disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("d"):
            details = (details + 1) % 3
        elif key == ord("m"):
            show_mask = not show_mask
        elif key == ord("x"):
            sc, tr = ScanState(), None
            memory.clear()
            say("new scan started")
        elif key == ord("l"):
            if STATE_FILE.exists():
                tr = Tracker.load(STATE_FILE)
                guide.start(tr.state)
                say(f"loaded {STATE_FILE.name} ({len(tr.history)} moves) - solving")
            else:
                say(f"no {STATE_FILE.name} yet - finish a scan first")
        elif key == ord("z") and tr is not None:
            if tr.undo():
                tr.save(STATE_FILE)
                guide.start(tr.state)
                say(f"undid the last detection ({len(tr.history)} moves now)")
            else:
                say("nothing to undo")
        elif key == ord("n") and tr is not None:
            guide.start(tr.state)
            say("working out a new solution")
        elif key == ord("g"):
            show_grid = not show_grid
        elif key in (ord(" "), ord("s")):
            if key == ord("s"):
                SNAPSHOT_DIR.mkdir(exist_ok=True)
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(SNAPSHOT_DIR / f"live_raw_{stamp}.png"), frame)
                cv2.imwrite(str(SNAPSHOT_DIR / f"live_overlay_{stamp}.png"), disp)
                say(f"Saved snapshot {stamp}")
            print_stickers(stickers)
            print_faces(faces)
            if tr is None:
                print_scan(sc)
            else:
                print_tracker(tr)
                print("  plan:", " ".join(guide.plan[guide.index:]) or "-", flush=True)
        elif key in PARAM_KEYS:
            name, step, lo, hi = PARAM_KEYS[key]
            value = float(np.clip(getattr(params, name) + step, lo, hi))
            setattr(params, name, round(value, 2) if isinstance(step, float) else int(value))
            print(f"{name} -> {getattr(params, name)}", flush=True)

    VISION_FILE.write_text(json.dumps(asdict(params), indent=2) + "\n")
    print(f"Saved {VISION_FILE.name}", flush=True)
    cam.stop()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
