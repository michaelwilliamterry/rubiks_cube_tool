"""Live cube tutor (roadmap step 2): perception, scanning, and move tracking.

Shows the C922 feed with every detected sticker outlined in its detected color (round
centers as ellipses, corner points in pink). Each face that can be named (center color) and
oriented shows its color name on the center and every sticker's row/column in the standard
net; amber labels = not named/oriented yet. The cube net sits in the bottom-right corner.

Phase 1, scanning: every frame votes on the colors it sees and the net keeps them (solid =
known, small inset = seen but not settled, hatched = never seen; faces in view outlined).
The status line says which face to show next. When all 54 are known and the cube is legal,
the app switches to phase 2 and saves the cube to cube_state.json.

Phase 2, tracking: turn the cube however you like. When what the camera sees stops matching
the known cube, the app works out which turn(s) explain it (up to three between views) and
updates the net. If several turns fit what is visible, it says which face to show. The state
is saved after every detected move.

Keys
  x       start a new scan (forget everything)
  l       load the last saved cube (cube_state.json) and go straight to tracking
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

import cv2
import numpy as np

import preview
from cube_vision import cube, net
from cube_vision.faces import draw_faces, find_faces, project
from cube_vision.orient import (RotationMemory, draw_oriented, lone_groups, observations,
                                orient_by_state, orient_faces)
from cube_vision.scan import ScanState, legality
from cube_vision.stickers import DetectParams, detect_stickers, draw_stickers
from cube_vision.tracker import Tracker
from cube_vision.arrows import draw_check, draw_move, draw_move_on_net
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


def scan_status(sc, oriented):
    """One-line instruction for the scanning phase."""
    n = sc.known_count()
    if sc.complete():
        problems = legality(sc.colors())
        if not problems:
            return "SCAN COMPLETE - legal cube, ready for moves"
        return f"SCAN COMPLETE but {problems[0]} - press x to rescan"
    if any(o.letter and o.rot is None for o in oriented):
        return f"SCANNING {n}/54 - tilt the cube so a second face shows"
    return f"SCANNING {n}/54 - show the {sc.next_face()} face"


def track_status(tr, in_view=()):
    """One-line status for the tracking phase."""
    n = len(tr.history)
    if tr.ambiguous():
        return f"TRACKING - {len(tr.hyps)} possible moves fit - show the {tr.face_to_show(in_view)} face"
    if tr.unexplained > 45:
        return "TRACKING - can't match what I see to the cube - press x to rescan"
    last = f"   last: {tr.history[-1]} ({cube.describe(tr.history[-1])})" if n else ""
    return f"TRACKING - {n} move{'s' if n != 1 else ''} so far{last}"


def guide_status(tr, guide, drawn, in_view):
    """Status line once the cube is known: the next move, or why there isn't one."""
    if tr.ambiguous() or tr.unexplained > 45:
        return track_status(tr, in_view)
    if guide.solving:
        return "working out a solution..."
    if guide.done(tr.state):
        return f"SOLVED!  ({len(tr.history)} moves tracked)"
    m = guide.next_move
    if m is None:
        return track_status(tr, in_view)
    color = cube.CENTER_COLOR[m[0]]
    text = f"MOVE {guide.index + 1}/{len(guide.plan)}: {m} - {cube.describe(m)}"
    return text if drawn else f"{text} - show the {color} face"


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


def main():
    settings = preview.load_settings()
    params = load_params()
    cap = preview.open_camera(settings.get("camera_index", 1))
    preview.apply_settings(cap, settings)
    cam = CameraThread(cap)
    print(f"Camera settings: {settings}\nDetection: {asdict(params)}", flush=True)

    window = "Cube tutor"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    show_mask = False
    show_grid = False
    last_seq, frames, t_fps, fps, det_ms = -1, 0, time.time(), 0.0, 0.0
    flash, flash_until = "", 0.0
    stickers, frame = [], None
    sc, tr = ScanState(), None          # tr is set once the scan is complete (phase 2)
    memory = RotationMemory()           # carries face rotations across frames
    guide = Guide()                     # solution and progress through it
    check_until = 0.0                   # show a check mark until then (planned move confirmed)
    CHECK_SECONDS = 1.0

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
        oriented = memory.apply(orient_faces(faces), now)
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
            result = tr.update(observations(oriented), lone=lone_groups(oriented), expected=expected)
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
        draw_stickers(disp, stickers, labels=False)
        draw_faces(disp, faces, labels=False, grid=show_grid)
        draw_oriented(disp, oriented)
        in_view = {o.letter for o in oriented if o.letter and o.rot is not None}
        drawn = False
        if tr is not None and not tr.ambiguous() and guide.next_move:
            drawn = draw_move(disp, oriented, guide.next_move)
        if tr is None:
            known, pending = sc.net_state()
            status = scan_status(sc, oriented)
        else:
            known, pending = tracker_net(tr)
            status = guide_status(tr, guide, drawn, in_view)
        net.draw_net(disp, known, pending, highlight=in_view,
                     title="scanning" if tr is None else "tracked cube")
        if tr is not None and not tr.ambiguous() and guide.next_move:
            draw_move_on_net(disp, net.net_layout(disp.shape), guide.next_move)
        if time.time() < check_until:
            centers = [project(o.face.H, [[0, 0]])[0] for o in oriented if o.face.H is not None]
            c = np.mean(centers, axis=0) if centers else (disp.shape[1] / 2, disp.shape[0] / 3)
            draw_check(disp, c, 140, strength=min(1.0, 2 * (check_until - time.time()) / CHECK_SECONDS))
        on_faces = sum(len(f.members) for f in faces)
        preview.draw_text_panel(disp, [status], origin=(0, 0), scale=0.85, line_h=34)
        preview.draw_text_panel(disp, [
            f"{fps:4.1f} fps   vision {det_ms:4.1f} ms   {len(stickers)} stickers, "
            f"{len(faces)} faces ({on_faces} placed, {len(unused)} stray)",
            f"black < {params.dark_thresh} [t/T]   local {params.local_ratio:.2f} [r/R]   "
            f"edge {params.edge_thresh:.0f} [e/E]",
            "x=new scan  l=load saved  z=undo  n=re-solve  m=mask  g=grids  SPACE=print  s=save  q=quit",
        ], origin=(0, 50), scale=0.55, line_h=22)
        if time.time() < flash_until:
            preview.draw_text_panel(disp, [flash], origin=(0, disp.shape[0] - 50), scale=0.8, line_h=32)
        cv2.imshow(window, disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord("m"):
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
