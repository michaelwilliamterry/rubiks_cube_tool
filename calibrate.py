"""Camera calibration using a checkerboard drawn on a screen.

Shows a full-screen checkerboard on one monitor (default: the laptop screen) and the
live C922 view on the other. It then walks you through a list of camera positions:
a cyan box on the camera view shows where the board should appear next, and the text
says how to tilt the camera. Hold still once the board is there; it beeps on capture.
After all targets (or 'c' with enough views) it runs cv2.calibrateCamera and writes
camera_intrinsics.json.

The camera uses the locked settings from camera_settings.json (written by preview.py).
Focus changes the lens model, so calibrate at the same focus you will use later.

Keys (with either window focused)
  c       calibrate now (needs at least MIN_VIEWS captures)
  n       skip the current target
  u       undo last capture
  ESC/q   quit without calibrating

Usage:
  .venv\\Scripts\\python.exe calibrate.py --info            list monitors and square size
  .venv\\Scripts\\python.exe calibrate.py [--square-mm 20.97]
"""

import argparse
import ctypes
import json
import time
import winsound
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

import preview

ROOT = Path(__file__).resolve().parent
OUT_FILE = ROOT / "camera_intrinsics.json"
IMAGE_DIR = ROOT / "calib_images"

COLS, ROWS = 9, 6            # inner corners -> a 10 x 7 board of squares
MIN_VIEWS = 12
NOVELTY = 0.08               # how different a view must be from all previous ones
STILL_PX = 3.0               # max mean corner motion between frames (handheld blur guard)
STILL_FRAMES = 4             # ...for this many consecutive frames

# Guided targets: where the inner-corner grid should appear in the camera image
# (centre x, centre y as fractions of the frame, width as a fraction of frame width)
# plus how to angle the camera, and an optional required tilt ("h" = seen from the
# left/right, "v" = seen from above/below). Varied position, distance and tilt give a good model.
TARGETS = [
    (0.50, 0.50, 0.60, "straight on, board fills the box"),
    (0.50, 0.50, 0.35, "straight on, move the camera farther back"),
    (0.27, 0.28, 0.40, "straight on"),
    (0.73, 0.28, 0.40, "straight on"),
    (0.27, 0.72, 0.40, "straight on"),
    (0.73, 0.72, 0.40, "straight on"),
    (0.50, 0.50, 0.50, "swing the camera to the LEFT so you see the board at an angle", "h"),
    (0.50, 0.50, 0.50, "swing the camera to the RIGHT so you see the board at an angle", "h"),
    (0.50, 0.50, 0.50, "raise the camera and point it DOWN at the board", "v"),
    (0.50, 0.50, 0.50, "lower the camera and point it UP at the board", "v"),
    (0.30, 0.30, 0.40, "angled: camera to the left", "h"),
    (0.70, 0.30, 0.40, "angled: camera to the right", "h"),
    (0.30, 0.70, 0.40, "angled: camera raised", "v"),
    (0.70, 0.70, 0.40, "angled: camera lowered", "v"),
    (0.50, 0.25, 0.45, "straight on"),
    (0.50, 0.75, 0.45, "straight on"),
    (0.22, 0.50, 0.35, "straight on"),
    (0.78, 0.50, 0.35, "straight on"),
    (0.50, 0.50, 0.70, "close up, rotate the camera about 20 degrees"),
    (0.50, 0.50, 0.45, "rotate the camera about 20 degrees the other way"),
]
TILT_MIN = 0.15             # required |log| ratio of opposite board edges for tilted targets
POS_TOL = 0.12               # how close the board centre must be to the target centre
SIZE_TOL = 0.45              # allowed relative error in board width


# ---------------------------------------------------------------- monitors

def make_dpi_aware():
    """So window coordinates and image pixels are real screen pixels (no 200% scaling)."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        ctypes.windll.user32.SetProcessDPIAware()


class MONITORINFOEXW(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.DWORD), ("rcMonitor", wintypes.RECT),
                ("rcWork", wintypes.RECT), ("dwFlags", wintypes.DWORD),
                ("szDevice", wintypes.WCHAR * 32)]


def list_monitors():
    user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
    monitors = []

    def callback(hmon, _hdc, _rect, _data):
        info = MONITORINFOEXW()
        info.cbSize = ctypes.sizeof(MONITORINFOEXW)
        user32.GetMonitorInfoW(hmon, ctypes.byref(info))
        r = info.rcMonitor
        hdc = gdi32.CreateDCW("DISPLAY", info.szDevice, None, None)
        width_mm, height_mm = gdi32.GetDeviceCaps(hdc, 4), gdi32.GetDeviceCaps(hdc, 6)  # HORZSIZE, VERTSIZE
        gdi32.DeleteDC(hdc)
        monitors.append({
            "device": info.szDevice, "primary": bool(info.dwFlags & 1),
            "x": r.left, "y": r.top, "w": r.right - r.left, "h": r.bottom - r.top,
            "width_mm": width_mm, "height_mm": height_mm,
        })
        return True

    proc = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p,
                              ctypes.POINTER(wintypes.RECT), ctypes.c_void_p)
    user32.EnumDisplayMonitors(None, None, proc(callback), None)
    monitors.sort(key=lambda m: not m["primary"])   # primary (laptop) first
    return monitors


# ---------------------------------------------------------------- board

def board_layout(mon):
    """Square size in screen pixels: as large as fits with a one-square white margin."""
    return int(min(mon["w"] / (COLS + 1 + 2), mon["h"] / (ROWS + 1 + 2)))


def render_board(mon, sq, top="", bottom=""):
    img = np.full((mon["h"], mon["w"]), 255, np.uint8)
    bw, bh = sq * (COLS + 1), sq * (ROWS + 1)
    x0, y0 = (mon["w"] - bw) // 2, (mon["h"] - bh) // 2
    for r in range(ROWS + 1):
        for c in range(COLS + 1):
            if (r + c) % 2 == 0:
                img[y0 + r * sq:y0 + (r + 1) * sq, x0 + c * sq:x0 + (c + 1) * sq] = 0
    # Grey text in the white margins, kept clear of the board so detection ignores it.
    scale = sq / 110
    for text, y in ((top, y0 - sq // 3), (bottom, y0 + bh + sq // 2)):
        if text:
            cv2.putText(img, text, (x0, y), cv2.FONT_HERSHEY_SIMPLEX, scale, 120, 3, cv2.LINE_AA)
    return img


def estimated_square_mm(mon, sq):
    if mon["width_mm"] <= 0:
        return None
    return sq * mon["width_mm"] / mon["w"]


# ---------------------------------------------------------------- capture logic

def view_descriptor(corners, shape):
    """Outer four corners, normalised to image size: changes with position, scale and tilt."""
    h, w = shape[:2]
    pts = corners.reshape(ROWS, COLS, 2)
    outer = np.array([pts[0, 0], pts[0, -1], pts[-1, -1], pts[-1, 0]], np.float64)
    return (outer / [w, h]).ravel()


def is_novel(desc, descs):
    return all(np.linalg.norm(desc - d) > NOVELTY for d in descs)


def board_center_width(corners, shape):
    h, w = shape[:2]
    pts = corners.reshape(-1, 2)
    cx, cy = pts.mean(axis=0) / [w, h]
    return cx, cy, (pts[:, 0].max() - pts[:, 0].min()) / w


def target_rect(target, shape):
    h, w = shape[:2]
    tx, ty, tw = target[:3]
    bw = tw * w
    bh = bw * (ROWS - 1) / (COLS - 1)
    return (int(tx * w - bw / 2), int(ty * h - bh / 2), int(tx * w + bw / 2), int(ty * h + bh / 2))


def tilt(corners):
    """|log| ratio of the left/right edge lengths ("h") and top/bottom edge lengths ("v").
    Both are 0 for a straight-on view and grow as the camera views the board at an angle."""
    pts = corners.reshape(ROWS, COLS, 2).astype(np.float64)
    tl, tr, br, bl = pts[0, 0], pts[0, -1], pts[-1, -1], pts[-1, 0]
    n = np.linalg.norm
    return {"h": abs(np.log(n(bl - tl) / n(br - tr))), "v": abs(np.log(n(tr - tl) / n(br - bl)))}


def required_tilt(target):
    return target[4] if len(target) > 4 else None


def matches_target(corners, shape, target):
    cx, cy, bw = board_center_width(corners, shape)
    tx, ty, tw = target[:3]
    axis = required_tilt(target)
    tilted = axis is None or tilt(corners)[axis] > TILT_MIN
    return np.hypot(cx - tx, cy - ty) < POS_TOL and abs(bw - tw) / tw < SIZE_TOL and tilted


def guidance(corners, shape, target):
    """Plain-language hint for getting the board into the target box."""
    if corners is None:
        return "point the camera at the checkerboard"
    cx, cy, bw = board_center_width(corners, shape)
    tx, ty, tw = target[:3]
    hints = []
    # Moving the camera right makes the board move left in the image, so invert.
    if cx - tx > POS_TOL * 0.7:
        hints.append("aim camera right")
    elif tx - cx > POS_TOL * 0.7:
        hints.append("aim camera left")
    if cy - ty > POS_TOL * 0.7:
        hints.append("aim camera down")
    elif ty - cy > POS_TOL * 0.7:
        hints.append("aim camera up")
    if bw > tw * (1 + SIZE_TOL * 0.7):
        hints.append("move back")
    elif bw < tw * (1 - SIZE_TOL * 0.7):
        hints.append("move closer")
    axis = required_tilt(target)
    if axis and tilt(corners)[axis] <= TILT_MIN:
        hints.append("tilt the camera more" + (" (left/right)" if axis == "h" else " (up/down)"))
    return ", ".join(hints) if hints else "in the box - HOLD STILL"


def detect(gray):
    found, corners = cv2.findChessboardCornersSB(
        gray, (COLS, ROWS), flags=cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_EXHAUSTIVE)
    # OpenCV 5 returns (N, 2); normalise to the classic (N, 1, 2) layout.
    return corners.reshape(-1, 1, 2).astype(np.float32) if found else None


def calibrate(views, image_size, square_mm):
    objp = np.zeros((ROWS * COLS, 3), np.float32)
    objp[:, :2] = np.mgrid[0:COLS, 0:ROWS].T.reshape(-1, 2) * square_mm

    def run(img_pts):
        rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
            [objp] * len(img_pts), img_pts, image_size, None, None)
        errs = []
        for p, rv, tv in zip(img_pts, rvecs, tvecs):
            proj, _ = cv2.projectPoints(objp, rv, tv, K, dist)
            errs.append(float(np.sqrt(np.mean(np.sum((proj - p) ** 2, axis=2)))))
        return rms, K, dist, errs

    rms, K, dist, errs = run(views)
    # Drop outlier views (blur, glare, mis-detections) once and recalibrate.
    cutoff = max(2.5 * np.median(errs), 0.5)
    keep = [v for v, e in zip(views, errs) if e <= cutoff]
    dropped = len(views) - len(keep)
    if dropped and len(keep) >= MIN_VIEWS:
        rms, K, dist, errs = run(keep)
    else:
        dropped = 0
    return rms, K, dist, errs, dropped


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--square-mm", type=float, help="measured size of one square in mm")
    ap.add_argument("--board-monitor", type=int, default=0, help="monitor index for the board")
    ap.add_argument("--info", action="store_true", help="list monitors and exit")
    args = ap.parse_args()

    make_dpi_aware()
    monitors = list_monitors()
    for i, m in enumerate(monitors):
        sq = board_layout(m)
        est = estimated_square_mm(m, sq)
        print(f"[{i}] {m['device']} {'primary ' if m['primary'] else ''}{m['w']}x{m['h']} at "
              f"({m['x']},{m['y']}), {m['width_mm']}x{m['height_mm']} mm -> square {sq}px"
              + (f" ~ {est:.2f} mm" if est else ""))
    if args.info:
        return

    board_mon = monitors[args.board_monitor]
    sq = board_layout(board_mon)
    square_mm = args.square_mm or estimated_square_mm(board_mon, sq)
    if not args.square_mm:
        # Square size only scales the board poses; the intrinsics (K, distortion) don't depend on it.
        print(f"Using square size {square_mm:.2f} mm from the monitor's EDID "
              f"(pass --square-mm to override).")
    view_mon = next((m for i, m in enumerate(monitors) if i != args.board_monitor), None)

    settings = preview.load_settings()
    cap = preview.open_camera(settings.get("camera_index", 1))
    preview.apply_settings(cap, settings)
    print(f"Camera settings: {settings}", flush=True)

    cv2.namedWindow("board", cv2.WINDOW_NORMAL)
    cv2.moveWindow("board", board_mon["x"], board_mon["y"])
    cv2.setWindowProperty("board", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    if view_mon:
        cv2.namedWindow("camera", cv2.WINDOW_NORMAL)
        cv2.moveWindow("camera", view_mon["x"] + 40, view_mon["y"] + 40)
        cv2.resizeWindow("camera", 1600, 900)

    IMAGE_DIR.mkdir(exist_ok=True)
    for old in IMAGE_DIR.glob("view_*.png"):
        old.unlink()
    views, descs = [], []
    coverage = None
    prev_corners, still_count, last_capture = None, 0, 0.0
    flash_until = 0.0
    t_idx = 0
    board_text, board_img = None, None

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        if coverage is None:
            coverage = np.zeros(frame.shape[:2], np.uint8)
        target = TARGETS[t_idx] if t_idx < len(TARGETS) else None
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners = detect(gray)

        if corners is not None and prev_corners is not None and \
                np.mean(np.linalg.norm(corners - prev_corners, axis=-1)) < STILL_PX:
            still_count += 1
        else:
            still_count = 0
        prev_corners = corners

        if corners is not None and still_count >= STILL_FRAMES and time.time() - last_capture > 0.7:
            desc = view_descriptor(corners, frame.shape)
            on_target = target is None or matches_target(corners, frame.shape, target)
            if on_target and is_novel(desc, descs):
                views.append(corners.copy())
                descs.append(desc)
                last_capture = time.time()
                flash_until = last_capture + 0.8
                cv2.imwrite(str(IMAGE_DIR / f"view_{len(views):02d}.png"), frame)
                cv2.fillConvexPoly(coverage, cv2.convexHull(corners.astype(np.int32)), 255)
                winsound.Beep(1200, 120)
                print(f"Captured view {len(views)} (target {t_idx + 1}/{len(TARGETS)})", flush=True)
                t_idx += 1
                target = TARGETS[t_idx] if t_idx < len(TARGETS) else None

        # ---- status text
        n_t = len(TARGETS)
        if time.time() < flash_until:
            status = "CAPTURED!  next position..."
        elif target is None:
            status = "all targets done - press c to calibrate"
        elif corners is None:
            status = "BOARD NOT FOUND - point the camera at the checkerboard"
        else:
            status = guidance(corners, frame.shape, target).upper()
            if status.endswith("HOLD STILL") and still_count >= STILL_FRAMES:
                if not is_novel(view_descriptor(corners, frame.shape), descs):
                    status = "TOO SIMILAR TO AN EARLIER VIEW - change the angle a bit"
        step = f"Position {min(t_idx + 1, n_t)}/{n_t}" + (f": {target[3]}" if target else "")

        top = f"{step}"
        bottom = f"{len(views)} captured   {status}"
        if (top, bottom) != board_text:
            board_text = (top, bottom)
            board_img = render_board(board_mon, sq, top, bottom)
        cv2.imshow("board", board_img)

        if view_mon:
            disp = frame.copy()
            tint = np.zeros_like(disp)
            tint[coverage > 0] = (0, 70, 0)
            disp = cv2.add(disp, tint)
            if target:
                x0, y0, x1, y1 = target_rect(target, disp.shape)
                cv2.rectangle(disp, (x0, y0), (x1, y1), (255, 255, 0), 3)
            if corners is not None:
                cv2.drawChessboardCorners(disp, (COLS, ROWS), corners, True)
            if time.time() < flash_until:
                cv2.rectangle(disp, (0, 0), (disp.shape[1] - 1, disp.shape[0] - 1), (0, 255, 0), 12)
            preview.draw_text_panel(disp, [step, status], scale=0.9, line_h=34)
            preview.draw_text_panel(disp, [
                f"{len(views)} captured (min {MIN_VIEWS})   cyan box = where the board should appear",
                "c = calibrate now   n = skip position   u = undo   q = quit",
            ], origin=(0, disp.shape[0] - 80), scale=0.6, line_h=26)
            cv2.imshow("camera", disp)

        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord("q")):
            print("Quit without calibrating.")
            break
        if key == ord("n") and target is not None:
            t_idx += 1
            print(f"Skipped to target {t_idx + 1}", flush=True)
        if key == ord("u") and views:
            views.pop(); descs.pop()
            t_idx = max(0, t_idx - 1)
            coverage[:] = 0
            for v in views:
                cv2.fillConvexPoly(coverage, cv2.convexHull(v.astype(np.int32)), 255)
            print(f"Undid last view, {len(views)} left", flush=True)
        done = target is None and len(views) >= MIN_VIEWS
        if done or (key == ord("c") and len(views) >= MIN_VIEWS):
            cv2.destroyAllWindows()
            h, w = frame.shape[:2]
            print(f"Calibrating with {len(views)} views...", flush=True)
            rms, K, dist, errs, dropped = calibrate(views, (w, h), square_mm)
            result = {
                "image_size": [w, h],
                "camera_matrix": K.tolist(),
                "dist_coeffs": dist.ravel().tolist(),
                "rms_px": rms,
                "views_used": len(views) - dropped,
                "views_dropped": dropped,
                "square_mm": square_mm,
                "camera_settings": settings,
                "date": time.strftime("%Y-%m-%d %H:%M"),
            }
            OUT_FILE.write_text(json.dumps(result, indent=2) + "\n")
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            hfov = 2 * np.degrees(np.arctan(w / (2 * fx)))
            print(f"RMS reprojection error: {rms:.3f} px ({dropped} outlier views dropped)")
            print(f"fx {fx:.1f}  fy {fy:.1f}  cx {cx:.1f}  cy {cy:.1f}  horizontal FOV {hfov:.1f} deg")
            print(f"dist {np.round(dist.ravel(), 4).tolist()}")
            print(f"Saved {OUT_FILE.name}")
            break
        if key == ord("c") and len(views) < MIN_VIEWS:
            print(f"Need at least {MIN_VIEWS} views, have {len(views)}", flush=True)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
