"""Step 1: live preview with locked camera settings.

Opens the Logitech C922 via DirectShow at 1280x720, turns off autofocus, auto exposure
and auto white balance, and lets you adjust fixed values from the keyboard. A 3x3 guide
grid is drawn in the center; press SPACE to print the average HSV of each cell.

Keys
  e / E   exposure  - / +   (DirectShow log2 seconds: -6 = 1/64 s, -5 = 1/32 s)
  g / G   gain      - / +
  f / F   focus     - / +   (0 = far, larger = nearer)
  w / W   white balance temperature - / + (Kelvin)
  [ / ]   guide grid smaller / larger
  SPACE   print average HSV per grid cell
  s       save settings to camera_settings.json and a raw frame to snapshots/
  d       open the driver's own settings dialog
  q / ESC quit (settings are saved on exit)

Usage: .venv\\Scripts\\python.exe preview.py [camera_index]
"""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
SETTINGS_FILE = ROOT / "camera_settings.json"
SNAPSHOT_DIR = ROOT / "snapshots"

WIDTH, HEIGHT = 1280, 720

DEFAULTS = {
    "exposure": -6,      # log2 seconds; C922 accepts roughly -11..-2
    "gain": 64,          # 0..255
    "focus": 40,         # 0..255, C922 moves in steps of 5
    "wb_temperature": 4500,  # 2000..6500 K
    "grid_size": 300,    # side of the guide square in pixels
}

# (key, step, min, max)
LIMITS = {
    "exposure": (1, -13, -1),
    "gain": (8, 0, 255),
    "focus": (5, 0, 255),
    "wb_temperature": (100, 2000, 6500),
    "grid_size": (20, 120, 680),
}

KEYMAP = {
    ord("e"): ("exposure", -1), ord("E"): ("exposure", +1),
    ord("g"): ("gain", -1), ord("G"): ("gain", +1),
    ord("f"): ("focus", -1), ord("F"): ("focus", +1),
    ord("w"): ("wb_temperature", -1), ord("W"): ("wb_temperature", +1),
    ord("["): ("grid_size", -1), ord("]"): ("grid_size", +1),
}


def load_settings():
    settings = dict(DEFAULTS)
    if SETTINGS_FILE.exists():
        try:
            settings.update(json.loads(SETTINGS_FILE.read_text()))
        except (json.JSONDecodeError, OSError) as exc:
            print(f"Could not read {SETTINGS_FILE.name} ({exc}); using defaults")
    return settings


def save_settings(settings):
    SETTINGS_FILE.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Saved settings to {SETTINGS_FILE.name}: {settings}", flush=True)


def open_camera(index):
    # MJPG is needed for 30 fps at 720p on the C922 (YUY2 is capped at 10 fps).
    # It must be passed as an open-time parameter: setting the frame size after
    # opening makes DirectShow fall back to YUY2.
    params = [
        cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"),
        cv2.CAP_PROP_FRAME_WIDTH, WIDTH,
        cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT,
        cv2.CAP_PROP_FPS, 30,
    ]
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW, params)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index} with DirectShow")
    fmt = fourcc_str(cap)
    print(f"Pixel format: {fmt}", flush=True)
    if fmt != "MJPG":
        print("WARNING: camera is not in MJPG mode; expect ~10 fps at 720p", flush=True)
    return cap


def fourcc_str(cap):
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))


def find_focus_camera(max_index=4):
    """Return the first camera index that exposes manual focus (the C922 does;
    integrated laptop cameras usually report -1). Falls back to 0."""
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
        try:
            if cap.isOpened() and cap.get(cv2.CAP_PROP_FOCUS) != -1:
                return i
        finally:
            cap.release()
    print("No camera with focus control found; using index 0", flush=True)
    return 0


def lock_auto_modes(cap):
    # DirectShow: 0.25 = manual exposure (0.75 would be auto).
    cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)
    cap.set(cv2.CAP_PROP_AUTO_WB, 0)


def apply_settings(cap, settings):
    lock_auto_modes(cap)
    cap.set(cv2.CAP_PROP_EXPOSURE, settings["exposure"])
    cap.set(cv2.CAP_PROP_GAIN, settings["gain"])
    cap.set(cv2.CAP_PROP_FOCUS, settings["focus"])
    cap.set(cv2.CAP_PROP_WB_TEMPERATURE, settings["wb_temperature"])


def read_back(cap):
    return {
        "auto_exp": cap.get(cv2.CAP_PROP_AUTO_EXPOSURE),
        "exposure": cap.get(cv2.CAP_PROP_EXPOSURE),
        "gain": cap.get(cv2.CAP_PROP_GAIN),
        "autofocus": cap.get(cv2.CAP_PROP_AUTOFOCUS),
        "focus": cap.get(cv2.CAP_PROP_FOCUS),
        "auto_wb": cap.get(cv2.CAP_PROP_AUTO_WB),
        "wb": cap.get(cv2.CAP_PROP_WB_TEMPERATURE),
    }


def grid_cells(frame_shape, size):
    """Return (x0, y0, x1, y1) for the 9 cells, row-major, of a centered square."""
    h, w = frame_shape[:2]
    left, top = (w - size) // 2, (h - size) // 2
    step = size / 3
    cells = []
    for r in range(3):
        for c in range(3):
            cells.append((
                int(left + c * step), int(top + r * step),
                int(left + (c + 1) * step), int(top + (r + 1) * step),
            ))
    return cells


def inner(cell, frac=0.5):
    """Shrink a cell to its central part so sticker borders and gaps are ignored."""
    x0, y0, x1, y1 = cell
    mx, my = (x1 - x0) * (1 - frac) / 2, (y1 - y0) * (1 - frac) / 2
    return int(x0 + mx), int(y0 + my), int(x1 - mx), int(y1 - my)


def cell_hsv_stats(hsv, cell):
    x0, y0, x1, y1 = inner(cell)
    patch = hsv[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
    # Hue is circular (OpenCV range 0..179): red sits on both ends, so a plain mean
    # of 2 and 177 would give ~90 (cyan). Use a circular mean instead.
    angles = patch[:, 0] * (2 * np.pi / 180)
    mean_angle = np.arctan2(np.sin(angles).mean(), np.cos(angles).mean())
    h = (mean_angle * 180 / (2 * np.pi)) % 180
    # Spread of hue, in hue units, to spot glare or a cell straddling two stickers.
    r = np.hypot(np.sin(angles).mean(), np.cos(angles).mean())
    h_spread = np.sqrt(-2 * np.log(max(r, 1e-9))) * 180 / (2 * np.pi)
    s, v = patch[:, 1].mean(), patch[:, 2].mean()
    return h, s, v, h_spread


def print_hsv(frame, cells):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    stats = [cell_hsv_stats(hsv, c) for c in cells]
    print("\nAverage HSV per cell (H 0-179, S/V 0-255, ±hue spread):")
    for r in range(3):
        row = stats[r * 3:(r + 1) * 3]
        print("  " + " | ".join(
            f"H{h:5.1f} S{s:5.1f} V{v:5.1f} ±{sp:4.1f}" for h, s, v, sp in row))
    sys.stdout.flush()
    return stats


def draw_text_panel(display, lines, origin=(0, 0), scale=0.65, line_h=26):
    """Draw lines of white text on a semi-transparent dark panel (single pass, so the
    text stays crisp with OpenCV 5's font renderer)."""
    x, y = origin
    widths = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)[0][0] for t in lines]
    x1, y1 = x + max(widths) + 24, y + line_h * len(lines) + 12
    roi = display[y:y1, x:x1]
    roi[:] = (roi * 0.35).astype(roi.dtype)
    for i, text in enumerate(lines):
        cv2.putText(display, text, (x + 12, y + 4 + line_h * (i + 1) - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)


def draw_overlay(display, cells, settings, actual, fps, status=None):
    for cell in cells:
        x0, y0, x1, y1 = cell
        cv2.rectangle(display, (x0, y0), (x1, y1), (255, 255, 255), 2)
        ix0, iy0, ix1, iy1 = inner(cell)
        cv2.rectangle(display, (ix0, iy0), (ix1, iy1), (0, 255, 255), 1)

    lines = [
        f"exposure {settings['exposure']} (cam {actual['exposure']:.0f})  [e/E]",
        f"gain {settings['gain']} (cam {actual['gain']:.0f})  [g/G]",
        f"focus {settings['focus']} (cam {actual['focus']:.0f}, af {actual['autofocus']:.0f})  [f/F]",
        f"wb {settings['wb_temperature']}K (cam {actual['wb']:.0f}, auto {actual['auto_wb']:.0f})  [w/W]",
        f"{fps:4.1f} fps   SPACE=HSV  s=save  d=driver  q=quit",
    ]
    draw_text_panel(display, lines)
    if status:
        draw_text_panel(display, [status], origin=(0, display.shape[0] - 50), scale=0.8, line_h=32)


def main():
    settings = load_settings()
    if len(sys.argv) > 1:
        index = int(sys.argv[1])
    elif "camera_index" in settings:
        index = settings["camera_index"]
    else:
        index = find_focus_camera()
    settings["camera_index"] = index
    cap = open_camera(index)
    apply_settings(cap, settings)

    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    print(f"Camera {index} opened at {w:.0f}x{h:.0f}", flush=True)
    actual = read_back(cap)
    print(f"Requested: {settings}\nCamera reports: {actual}", flush=True)
    if actual["focus"] == -1 or actual["autofocus"] == -1:
        print("WARNING: this camera does not report focus control - is it the C922? "
              "Pass the right index: preview.py <index>", flush=True)

    window = "Rubik preview"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
    last, fps, frame_count = time.time(), 0.0, 0
    status, status_until = None, 0.0

    def flash(message, seconds=2.0):
        nonlocal status, status_until
        status, status_until = message, time.time() + seconds

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Frame grab failed", flush=True)
            time.sleep(0.05)
            continue

        frame_count += 1
        now = time.time()
        if now - last >= 1.0:
            fps, frame_count, last = frame_count / (now - last), 0, now
            actual = read_back(cap)

        cells = grid_cells(frame.shape, settings["grid_size"])
        display = frame.copy()
        draw_overlay(display, cells, settings, actual, fps,
                     status if now < status_until else None)
        cv2.imshow(window, display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key == ord(" "):
            print_hsv(frame, cells)
            flash("HSV printed")
        elif key == ord("s"):
            save_settings(settings)
            SNAPSHOT_DIR.mkdir(exist_ok=True)
            stamp = time.strftime("%Y%m%d_%H%M%S")
            cv2.imwrite(str(SNAPSHOT_DIR / f"raw_{stamp}.png"), frame)
            cv2.imwrite(str(SNAPSHOT_DIR / f"overlay_{stamp}.png"), display)
            print(f"Saved snapshots/raw_{stamp}.png and overlay_{stamp}.png", flush=True)
            print_hsv(frame, cells)
            flash(f"Saved snapshot {stamp} + settings")
        elif key == ord("d"):
            cap.set(cv2.CAP_PROP_SETTINGS, 1)
        elif key in KEYMAP:
            name, direction = KEYMAP[key]
            step, lo, hi = LIMITS[name]
            settings[name] = int(np.clip(settings[name] + direction * step, lo, hi))
            if name != "grid_size":
                apply_settings(cap, settings)
                actual = read_back(cap)
            print(f"{name} -> {settings[name]}", flush=True)

    save_settings(settings)
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
