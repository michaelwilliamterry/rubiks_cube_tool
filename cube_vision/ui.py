"""On-screen interface (user-chosen design, from design_mockups/):

  - a move path at the top: every move of the solution as a token on a track, done ones
    dimmed, the current one lit in its face's color, the ones to come outlined;
  - a frosted capsule under it: the next move ("Turn the white face", "half turn · U2",
    "1 of 6"), or scan progress, "Solved", and the other states; it flashes green when a
    planned move is confirmed;
  - a floating cube net at the bottom right (no panel, soft shadow, rounded cells);
  - move arrows in the color of the face being turned (on the cube and on the net);
  - a details panel (key `d`), small toasts for messages.

Resolution: the camera frame is 1280x720, but the screen is high-DPI (200 % here). The app
is DPI-aware and draws on the frame scaled up by SCALE (set_scale), so all of this is drawn
at the screen's real resolution. Sizes below are in points (1/SCALE display pixels);
positions passed to and returned by these functions are display pixels.

Text and the net are rendered with Pillow (anti-aliased Segoe UI, supersampled and scaled
down) into RGBA sprites that are cached and only re-rendered when their content changes;
per frame the app just blends them in, plus small blurred "frosted" regions.
"""

from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import cube
from .arrows import strip_canonical

SS = 2                                        # supersampling for sprites
SCALE = 1.0                                   # display pixels per point (set_scale)
K = SS * SCALE                                # sprite drawing pixels per point
FONT_DIR = Path("C:/Windows/Fonts")
FONT_FILES = {"light": "segoeuil.ttf", "regular": "segoeui.ttf", "semibold": "seguisb.ttf",
              "bold": "segoeuib.ttf"}

# Apple system colors (RGB) for the six sticker colors.
FACE_RGB = {"white": (242, 242, 247), "yellow": (255, 214, 10), "green": (48, 209, 88),
            "blue": (10, 132, 255), "red": (255, 69, 58), "orange": (255, 159, 10)}
FACE_BGR = {k: (b, g, r) for k, (r, g, b) in FACE_RGB.items()}
DARK_TEXT_ON = {"white", "yellow", "orange"}  # face colors that need dark text on them
UNKNOWN_RGBA = (120, 120, 128, 110)
TEXT = (255, 255, 255, 255)
TEXT_2 = (235, 235, 245, 165)                 # secondary label
TEXT_3 = (235, 235, 245, 115)                 # tertiary label
INK = (28, 28, 30, 255)
GREEN = (52, 199, 89, 255)

# Net geometry (from mockup 2).
NET_CELL, NET_GAP = 13, 2.5
NET_FACE_GAP = 1.5 * NET_GAP
NET_MARGIN = 40
NET_POS = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}

# Layout (points).
TOP = 18                                      # move path
PATH_H = 46
CAPSULE_H = 64

_fonts = {}
_cache = OrderedDict()
_masks = {}


def set_scale(s):
    """Draw everything at s display pixels per point (e.g. 2 on a 200 % screen)."""
    global SCALE, K
    SCALE, K = float(s), SS * float(s)
    _fonts.clear()
    _cache.clear()
    _masks.clear()


def P(v):
    """Points -> display pixels."""
    return v * SCALE


def font(weight, size):
    key = (weight, size)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(str(FONT_DIR / FONT_FILES[weight]), int(round(size * K)))
    return _fonts[key]


def text_width(s, weight, size):
    """Width in points."""
    return font(weight, size).getlength(s) / K


# ---------------------------------------------------------------- sprite plumbing

def sprite(key, w, h, draw_fn):
    """Cached sprite w x h points (draw_fn draws in K pixels per point), returned at display
    resolution as (BGR uint8, alpha float32 0..1 HxW), not premultiplied."""
    hit = _cache.get(key)
    if hit is not None:
        _cache.move_to_end(key)
        return hit
    im = Image.new("RGBA", (int(round(w * K)), int(round(h * K))), (0, 0, 0, 0))
    draw_fn(ImageDraw.Draw(im), im)
    im = im.resize((int(round(w * SCALE)), int(round(h * SCALE))), Image.LANCZOS)
    arr = np.asarray(im)
    rgba = (np.ascontiguousarray(arr[..., [2, 1, 0]]), arr[..., 3].astype(np.float32) / 255.0)
    _cache[key] = rgba
    while len(_cache) > 64:
        _cache.popitem(last=False)
    return rgba


def blend(img, rgba, x, y, opacity=1.0):
    """Alpha-blend a sprite onto img (BGR uint8) with its top-left at (x, y) display px."""
    bgr, alpha = rgba
    h, w = alpha.shape
    x, y = int(round(x)), int(round(y))
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    a = alpha[y0 - y:y1 - y, x0 - x:x1 - x]
    if opacity < 1:
        a = a * np.float32(opacity)
    _mix(img, x0, y0, x1, y1, bgr[y0 - y:y1 - y, x0 - x:x1 - x], a)


def _mix(img, x0, y0, x1, y1, src, a):
    """img[roi] = img * (1 - a) + src * a (uint8, a float32 HxW), with OpenCV's blendLinear."""
    roi = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = cv2.blendLinear(np.ascontiguousarray(roi), np.ascontiguousarray(src),
                                        np.ascontiguousarray(1 - a), np.ascontiguousarray(a))


def rounded_mask(w, h, radius):
    """Anti-aliased rounded-rectangle mask, w x h display px (float32 HxW)."""
    key = (int(w), int(h), int(radius))
    if key not in _masks:
        im = Image.new("L", (int(w) * SS, int(h) * SS), 0)
        ImageDraw.Draw(im).rounded_rectangle((0, 0, int(w) * SS - 1, int(h) * SS - 1), radius * SS, fill=255)
        _masks[key] = np.asarray(im.resize((int(w), int(h)), Image.LANCZOS)).astype(np.float32) / 255.0
    return _masks[key]


def frosted(img, x, y, w, h, radius, tint=(30, 30, 32), strength=0.52, blur=14):
    """Blur and tint a rounded rectangle of the frame (vibrancy). Display px, blur in points."""
    x, y, w, h = int(x), int(y), int(w), int(h)
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, img.shape[1]), min(y + h, img.shape[0])
    if x1 <= x0 or y1 <= y0:
        return
    pad = int(P(blur) * 2)
    px0, py0 = max(x0 - pad, 0), max(y0 - pad, 0)
    px1, py1 = min(x1 + pad, img.shape[1]), min(y1 + pad, img.shape[0])
    # Blur a small copy and scale it back up: looks the same, far cheaper.
    f = int(4 * SCALE)
    src = img[py0:py1, px0:px1]
    small = cv2.resize(src, (max(1, src.shape[1] // f), max(1, src.shape[0] // f)), interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), P(blur) / f)
    region = cv2.resize(small, (src.shape[1], src.shape[0]), interpolation=cv2.INTER_LINEAR)
    region = region[y0 - py0:y1 - py0, x0 - px0:x1 - px0]
    tint_img = np.empty_like(region)
    tint_img[:] = np.clip(np.round(tint), 0, 255).astype(np.uint8)
    region = cv2.addWeighted(region, 1 - strength, tint_img, strength, 0)
    m = rounded_mask(w, h, radius)[y0 - y:y1 - y, x0 - x:x1 - x]
    _mix(img, x0, y0, x1, y1, region, m)


# ---------------------------------------------------------------- glyphs (drawn in sprites, points)

def _arrow_glyph(d, cx, cy, r, color, width=2.2, ccw=False):
    """Circular arrow, like SF Symbols arrow.clockwise (mirrored for counter-clockwise).
    The head is a slim triangle along the circle's tangent so its direction reads at once."""
    sgn = -1 if ccw else 1
    a0, a1 = (-60, 205) if not ccw else (240, -25)               # leave room for the head
    t = np.radians(np.linspace(a0, a1, 40))
    pts = [((cx + r * np.cos(a)) * K, (cy + r * np.sin(a)) * K) for a in t]
    d.line(pts, fill=color, width=int(round(width * K)), joint="curve")
    end = np.radians(a1)
    tip = np.array([cx + r * np.cos(end), cy + r * np.sin(end)])
    v = sgn * np.array([-np.sin(end), np.cos(end)])               # tangent, direction of travel
    n = np.array([-v[1], v[0]])
    L, half = r * 0.95, r * 0.5
    tri = [tip + v * L * 0.75, tip - v * L * 0.25 + n * half, tip - v * L * 0.25 - n * half]
    d.polygon([(p[0] * K, p[1] * K) for p in tri], fill=color)


def _check_glyph(d, cx, cy, r, color, width=2.4):
    pts = [(cx - 0.55 * r, cy + 0.02 * r), (cx - 0.15 * r, cy + 0.42 * r), (cx + 0.6 * r, cy - 0.45 * r)]
    d.line([(x * K, y * K) for x, y in pts], fill=color, width=int(round(width * K)), joint="curve")
    for x, y in (pts[0], pts[2]):                               # round caps
        rr = width / 2
        d.ellipse(((x - rr) * K, (y - rr) * K, (x + rr) * K, (y + rr) * K), fill=color)


def _ring_glyph(d, cx, cy, r, frac, color, width=2.4):
    box = ((cx - r) * K, (cy - r) * K, (cx + r) * K, (cy + r) * K)
    d.ellipse(box, outline=(255, 255, 255, 70), width=int(round(width * K)))
    if frac > 0:
        d.arc(box, -90, -90 + 360 * min(frac, 1.0), fill=color, width=int(round(width * K)))


def _dot_glyph(d, cx, cy, r, color):
    d.ellipse(((cx - r) * K, (cy - r) * K, (cx + r) * K, (cy + r) * K), fill=color)


def _rrect(d, x0, y0, x1, y1, r, **kw):
    if "width" in kw:
        kw["width"] = max(1, int(round(kw["width"] * K)))
    d.rounded_rectangle((x0 * K, y0 * K, x1 * K, y1 * K), r * K, **kw)


# ---------------------------------------------------------------- move path

PATH_TOKEN, PATH_CUR, PATH_STEP = 30, 38, 42    # token size, current token size, spacing
PATH_MAX = 26                                   # tokens shown at once (window around current)


def move_path(img, plan, index, flash=0.0):
    """The solution as a path of tokens at the top center: done moves dimmed with a check
    line behind them, the current move lit in its face's color, the rest outlined.
    index == len(plan) means every move is done."""
    n = len(plan)
    if n == 0:
        return
    start = 0
    if n > PATH_MAX:
        start = int(np.clip(index - PATH_MAX // 3, 0, n - PATH_MAX))
    shown = list(range(start, min(n, start + PATH_MAX)))
    w = (len(shown) - 1) * PATH_STEP + PATH_CUR + 28
    h = PATH_H
    x, y = (img.shape[1] - P(w)) / 2, P(TOP)
    frosted(img, x, y, P(w), P(h), P(h / 2))

    def draw(d, im):
        cy = h / 2
        xs = [14 + PATH_CUR / 2 + k * PATH_STEP for k in range(len(shown))]
        # the track: walked part bright, the rest faint
        for k in range(len(shown) - 1):
            done = shown[k + 1] <= index
            col = (255, 255, 255, 150) if done else (255, 255, 255, 45)
            d.line(((xs[k] * K, cy * K), (xs[k + 1] * K, cy * K)), fill=col, width=int(round(2 * K)))
        for k, i in enumerate(shown):
            m = plan[i]
            name = cube.CENTER_COLOR[m[0]]
            rgb = FACE_RGB[name]
            cx = xs[k]
            if i == index:                                      # the move to make now
                s = PATH_CUR / 2
                _rrect(d, cx - s, cy - s, cx + s, cy + s, 11, fill=rgb + (255,))
                ink = INK if name in DARK_TEXT_ON else TEXT
                d.text((cx * K, cy * K), m, font=font("bold", 16), fill=ink, anchor="mm")
            elif i < index:                                     # done
                s = PATH_TOKEN / 2 - 3
                _rrect(d, cx - s, cy - s, cx + s, cy + s, 8, fill=rgb + (70,))
                d.text((cx * K, cy * K), m, font=font("semibold", 12), fill=TEXT_3, anchor="mm")
            else:                                               # to come
                s = PATH_TOKEN / 2
                _rrect(d, cx - s, cy - s, cx + s, cy + s, 9, fill=(40, 40, 44, 255),
                       outline=rgb + (230,), width=1.6)
                d.text((cx * K, cy * K), m, font=font("semibold", 13), fill=TEXT, anchor="mm")
        if start > 0:
            d.text((4 * K, cy * K), "‹", font=font("regular", 16), fill=TEXT_3, anchor="lm")
        if shown[-1] < n - 1:
            d.text(((w - 4) * K, cy * K), "›", font=font("regular", 16), fill=TEXT_3, anchor="rm")

    key = ("path", tuple(plan), index, start)
    blend(img, sprite(key, w, h, draw), x, y)


# ---------------------------------------------------------------- capsule

def capsule(img, icon, title, subtitle="", right="", accent=TEXT, progress=0.0, flash=0.0, below_path=False):
    """Top-center frosted capsule. icon: 'turn', 'turn_ccw', 'check', 'ring', 'dot' or None.
    flash (0..1): tint the whole capsule green, e.g. when a planned move is confirmed.
    below_path: leave room for the move path above it."""
    tw = max(text_width(title, "semibold", 19), text_width(subtitle, "regular", 15))
    rw = text_width(right, "regular", 15) if right else 0
    w = int(68 + tw + (36 + rw if right else 0) + 26)
    w = max(w, 300)
    x = (img.shape[1] - P(w)) / 2
    y = P(TOP + PATH_H + 10 if below_path else 26)
    if flash > 0:
        f = float(np.clip(flash, 0, 1))
        green = np.array(GREEN[2::-1], np.float32)                    # RGB -> BGR
        tint = (1 - f) * np.array((30, 30, 32), np.float32) + f * green
        frosted(img, x, y, P(w), P(CAPSULE_H), P(CAPSULE_H / 2), tint=tuple(tint), strength=0.52 + 0.4 * f)
    else:
        frosted(img, x, y, P(w), P(CAPSULE_H), P(CAPSULE_H / 2))

    def draw(d, im):
        cy = CAPSULE_H / 2
        if icon in ("turn", "turn_ccw"):
            _arrow_glyph(d, 40, cy, 12, accent, ccw=icon == "turn_ccw")
        elif icon == "check":
            _dot_glyph(d, 40, cy, 14, GREEN)
            _check_glyph(d, 40, cy, 9, TEXT)
        elif icon == "ring":
            _ring_glyph(d, 40, cy, 12, progress, accent)
        elif icon == "dot":
            _dot_glyph(d, 40, cy, 7, accent)
        ty = 13 if subtitle else cy - 13
        d.text((68 * K, ty * K), title, font=font("semibold", 19), fill=TEXT)
        if subtitle:
            d.text((68 * K, 37 * K), subtitle, font=font("regular", 15), fill=TEXT_2)
        if right:
            d.text(((w - 26) * K, cy * K), right, font=font("regular", 15), fill=TEXT_3, anchor="rm")

    key = ("capsule", icon, title, subtitle, right, accent, round(progress, 2), w)
    blend(img, sprite(key, w, CAPSULE_H, draw), x, y)


# ---------------------------------------------------------------- floating net

def net_size():
    """Net size in points."""
    fpx = 3 * NET_CELL + 2 * NET_GAP
    return 4 * fpx + 3 * NET_FACE_GAP, 3 * fpx + 2 * NET_FACE_GAP


def net_origin(shape):
    """Top-left of the net, display px."""
    nw, nh = net_size()
    return shape[1] - P(nw + NET_MARGIN), shape[0] - P(nh + NET_MARGIN)


def net_cell_center(shape, face, r, c):
    """Display-px center of a net cell (floats allowed for r, c)."""
    ox, oy = net_origin(shape)
    fpx = 3 * NET_CELL + 2 * NET_GAP
    fx, fy = NET_POS[face]
    x = ox + P(fx * (fpx + NET_FACE_GAP) + c * (NET_CELL + NET_GAP) + NET_CELL / 2)
    y = oy + P(fy * (fpx + NET_FACE_GAP) + r * (NET_CELL + NET_GAP) + NET_CELL / 2)
    return x, y


def draw_net(img, known, pending=None, highlight=()):
    """known / pending: face -> 9 colors (None = unknown); highlight: faces in view."""
    nw, nh = net_size()
    pad = 14
    W, H = nw + 2 * pad, nh + 2 * pad
    fpx = 3 * NET_CELL + 2 * NET_GAP

    def cells(d, dx, dy, shadow=False):
        for f, (cx, cy) in NET_POS.items():
            fx = dx + cx * (fpx + NET_FACE_GAP)
            fy = dy + cy * (fpx + NET_FACE_GAP)
            for i in range(9):
                r, c = divmod(i, 3)
                x, y = fx + c * (NET_CELL + NET_GAP), fy + r * (NET_CELL + NET_GAP)
                col = known[f][i]
                if shadow:
                    _rrect(d, x, y, x + NET_CELL, y + NET_CELL, 3, fill=(0, 0, 0, 255))
                elif col is not None:
                    _rrect(d, x, y, x + NET_CELL, y + NET_CELL, 3, fill=FACE_RGB[col] + (255,))
                else:
                    _rrect(d, x, y, x + NET_CELL, y + NET_CELL, 3, fill=UNKNOWN_RGBA)
                    p = pending[f][i] if pending else None
                    if p is not None:
                        k = NET_CELL * 0.27
                        _rrect(d, x + k, y + k, x + NET_CELL - k, y + NET_CELL - k, 2, fill=FACE_RGB[p] + (255,))
            if f in highlight and not shadow:
                _rrect(d, fx - 3, fy - 3, fx + fpx + 3, fy + fpx + 3, 5, outline=(255, 255, 255, 200), width=1.2)

    def draw(d, im):
        sh = Image.new("RGBA", im.size, (0, 0, 0, 0))
        cells(ImageDraw.Draw(sh), pad + 1.5, pad + 2.5, shadow=True)
        sh = sh.filter(ImageFilter.GaussianBlur(5 * K))
        a = np.asarray(sh).copy()
        a[..., 3] = (a[..., 3] * 0.6).astype(np.uint8)
        im.alpha_composite(Image.fromarray(a, "RGBA"))
        cells(d, pad, pad)

    key = ("net", tuple(tuple(known[f]) for f in cube.FACES),
           tuple(tuple(pending[f]) for f in cube.FACES) if pending else None, tuple(sorted(highlight)))
    ox, oy = net_origin(img.shape)
    blend(img, sprite(key, W, H, draw), ox - P(pad), oy - P(pad))


def draw_net_move(img, move):
    """Thin arrows for the next move on the net, in the turning face's color."""
    color = FACE_BGR[cube.CENTER_COLOR[move[0]]]
    q = {"": 1, "2": 2, "'": 3}[move[1:]]
    sign = -1 if q == 3 else 1
    t = np.radians(np.linspace(-135, -135 + sign * 270, 28))
    cx, cy = net_cell_center(img.shape, move[0], 1, 1)
    R = P(0.95 * (NET_CELL + NET_GAP))
    paths = [np.column_stack([cx + R * np.cos(t), cy + R * np.sin(t)])]
    for Y in cube.NEIGHBORS[move[0]]:
        (r0, c0), (r1, c1) = strip_canonical(move, Y)
        paths.append(np.array([net_cell_center(img.shape, Y, r0, c0), net_cell_center(img.shape, Y, r1, c1)]))
    for pts in paths:
        draw_arrow(img, pts, color, width=1.6, head=5.5, shadow=1.4)


# ---------------------------------------------------------------- arrows (used on the cube too)

def draw_arrow(img, pts, color, width=4.5, head=14.0, shadow=2.5):
    """Smooth arrow along pts (display px) with a filled head; a dark rim keeps it readable
    on any color. width / head / shadow in points."""
    pts = np.asarray(pts, np.float64)
    if len(pts) < 2:
        return
    width, head, shadow = P(width), P(head), P(shadow)
    tip, prev = pts[-1], pts[max(len(pts) - 4, 0)]
    v = (tip - prev) / (np.linalg.norm(tip - prev) + 1e-9)
    n = np.array([-v[1], v[0]])
    body = np.vstack([pts[:-1], tip - v * head * 0.6])            # stop the line under the head
    tri = np.array([tip + v * head * 0.3, tip - v * head + n * head * 0.62, tip - v * head - n * head * 0.62])
    S16 = 16
    line = np.round(body * S16).astype(np.int32)
    tri16 = np.round(tri * S16).astype(np.int32)
    rim = (20, 20, 22)
    if shadow:
        cv2.polylines(img, [line], False, rim, int(round(width + 2 * shadow)), cv2.LINE_AA, shift=4)
        grow = np.array([tip + v * (head * 0.3 + shadow * 1.4),
                         tip - v * (head + shadow) + n * (head * 0.62 + shadow * 1.6),
                         tip - v * (head + shadow) - n * (head * 0.62 + shadow * 1.6)])
        cv2.fillConvexPoly(img, np.round(grow * S16).astype(np.int32), rim, cv2.LINE_AA, shift=4)
    cv2.polylines(img, [line], False, color, int(round(width)), cv2.LINE_AA, shift=4)
    cv2.fillConvexPoly(img, tri16, color, cv2.LINE_AA, shift=4)


# ---------------------------------------------------------------- toast, details, hint, label

def toast(img, msg, opacity=1.0):
    """Small frosted message pill at the bottom center."""
    w = int(text_width(msg, "regular", 15) + 44)
    h = 40
    x, y = (img.shape[1] - P(w)) / 2, img.shape[0] - P(h + 30)
    if opacity >= 0.99:
        frosted(img, x, y, P(w), P(h), P(h / 2))

    def draw(d, im):
        d.text((w / 2 * K, h / 2 * K), msg, font=font("regular", 15), fill=TEXT, anchor="mm")

    blend(img, sprite(("toast", msg, w), w, h, draw), x, y, opacity=opacity)


def details(img, stats, extra=None):
    """Details panel (top left): stats; with `extra`, also thresholds and keys."""
    lines = [(l, "regular", 14, TEXT) for l in stats]
    if extra:
        lines.append(("", "regular", 8, TEXT))
        lines += [(l, "regular", 13, TEXT_2) for l in extra]
    w = int(max(text_width(l, wt, sz) for l, wt, sz, _ in lines) + 36)
    h = int(sum(sz * 1.55 for _, _, sz, _ in lines) + 26)
    x, y = P(22), P(22)
    frosted(img, x, y, P(w), P(h), P(16))

    def draw(d, im):
        ty = 13
        for l, wt, sz, col in lines:
            if l:
                d.text((18 * K, ty * K), l, font=font(wt, sz), fill=col)
            ty += sz * 1.55

    blend(img, sprite(("details", tuple(lines), w, h), w, h, draw), x, y)


def hint(img, msg):
    """Faint key hint at the bottom left."""
    w = int(text_width(msg, "regular", 13) + 4)

    def draw(d, im):
        d.text((0, 0), msg, font=font("regular", 13), fill=(255, 255, 255, 150))

    blend(img, sprite(("hint", msg), w, 22, draw), P(24), img.shape[0] - P(40))


def label(img, s, center, color_rgb):
    """Short bold label (e.g. the "2" of a half turn) in a color, with a dark rim.
    center in display px."""
    size = 34

    def draw(d, im):
        c = (size / 2 * K, size / 2 * K)
        d.text(c, s, font=font("bold", 21), fill=(20, 20, 22, 255), anchor="mm",
               stroke_width=int(round(2.5 * K)), stroke_fill=(20, 20, 22, 255))
        d.text(c, s, font=font("bold", 21), fill=tuple(color_rgb) + (255,), anchor="mm")

    blend(img, sprite(("label", s, tuple(color_rgb)), size, size, draw),
          center[0] - P(size / 2), center[1] - P(size / 2))
