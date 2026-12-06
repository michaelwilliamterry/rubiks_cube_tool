"""Render six UI style mockups on a real camera frame (design exploration only).

Uses the real vision pipeline for geometry (sticker outlines, face grids, move arrows), so
whatever style is chosen maps directly onto live.py. Text is drawn with Pillow (anti-aliased
Segoe UI) at 2x and downsampled, which is what the live app would need to do too.

    .venv\\Scripts\\python.exe design_mockups\\render_mockups.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cube_vision import arrows as A, cube as C, faces as F, orient as O, stickers as S  # noqa: E402

OUT = Path(__file__).resolve().parent
FRAME = ROOT / "snapshots" / "live_raw_20261201_214258.png"
SS = 2                                    # supersampling factor
FONTS = Path("C:/Windows/Fonts")

# Apple-style system colors
APPLE = {"white": (242, 242, 247), "yellow": (255, 214, 10), "green": (48, 209, 88),
         "blue": (10, 132, 255), "red": (255, 69, 58), "orange": (255, 159, 10)}


def font(weight, size):
    name = {"light": "segoeuil.ttf", "regular": "segoeui.ttf", "semibold": "seguisb.ttf",
            "bold": "segoeuib.ttf"}[weight]
    return ImageFont.truetype(str(FONTS / name), int(size * SS))


# ---------------------------------------------------------------- scene from the real pipeline

def build_scene():
    bgr = cv2.imread(str(FRAME))
    st, _ = S.detect_stickers(bgr)
    faces, _ = F.find_faces(st)
    ori = [o for o in O.orient_faces(faces) if o.letter and o.rot is not None]
    state = C.apply_seq(C.solved_state(), "R2 L2 U2 D2 F2 B2")     # the checkerboard in the photo
    plan = ["U2", "D2", "R2", "L2", "F2", "B2"]
    move = plan[0]
    # arrow geometry, image pixels
    arcs, strips = [], []
    for o in ori:
        if o.letter == move[0]:
            t = np.radians(np.linspace(-135, 135, 60))
            R = 0.95 * F.PITCH_MM
            arcs.append(F.project(o.face.H, np.column_stack([R * np.cos(t), R * np.sin(t)])))
        elif move[0] in C.NEIGHBORS[o.letter]:
            (r0, c0), (r1, c1) = A.strip_canonical(move, o.letter)
            line = np.linspace(A._mm(o, r0, c0), A._mm(o, r1, c1), 20)
            strips.append(F.project(o.face.H, line))
    stickers = []
    for o in ori:
        for m in o.face.members:
            stickers.append({"quad": m.sticker.quad, "center": m.sticker.center,
                             "ellipse": m.sticker.ellipse, "color": m.sticker.color})
    centers = {o.letter: F.project(o.face.H, [[0, 0]])[0] for o in ori}
    return {"rgb": cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "state": state, "plan": plan, "move": move,
            "arcs": arcs, "strips": strips, "stickers": stickers, "centers": centers}


# ---------------------------------------------------------------- drawing helpers (overlay at 2x)

class Canvas:
    def __init__(self, rgb):
        self.base = Image.fromarray(rgb).convert("RGBA")
        self.W, self.H = self.base.size
        self.layers = []

    def layer(self):
        im = Image.new("RGBA", (self.W * SS, self.H * SS), (0, 0, 0, 0))
        self.layers.append(im)
        return im, ImageDraw.Draw(im)

    def frosted(self, box, radius, tint=(28, 28, 30), alpha=0.55, blur=18, light=False):
        """Blur what's behind a rounded rectangle and tint it (vibrancy)."""
        x0, y0, x1, y1 = [int(v) for v in box]
        region = self.base.crop((x0, y0, x1, y1)).filter(ImageFilter.GaussianBlur(blur))
        tint_im = Image.new("RGBA", region.size, tint + (255,))
        region = Image.blend(region, tint_im, alpha)
        mask = Image.new("L", ((x1 - x0) * SS, (y1 - y0) * SS), 0)
        ImageDraw.Draw(mask).rounded_rectangle((0, 0, (x1 - x0) * SS - 1, (y1 - y0) * SS - 1),
                                               radius * SS, fill=255)
        mask = mask.resize(region.size, Image.LANCZOS)
        self.base.paste(region, (x0, y0), mask)

    def darken(self, amount=0.25, vignette=True):
        arr = np.asarray(self.base).astype(np.float32)
        if vignette:
            yy, xx = np.mgrid[0:self.H, 0:self.W]
            d = np.sqrt(((xx - self.W / 2) / (self.W / 2)) ** 2 + ((yy - self.H / 2) / (self.H / 2)) ** 2)
            f = 1 - amount * np.clip(d - 0.35, 0, 1) * 1.6
        else:
            f = np.full((self.H, self.W), 1 - amount)
        arr[..., :3] *= f[..., None]
        self.base = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGBA")

    def finish(self, path):
        out = self.base
        for im in self.layers:
            out = Image.alpha_composite(out, im.resize((self.W, self.H), Image.LANCZOS))
        out.convert("RGB").save(path, quality=95)


def P(pts):
    return [(float(x) * SS, float(y) * SS) for x, y in pts]


def text(d, xy, s, f, fill, anchor="la"):
    d.text((xy[0] * SS, xy[1] * SS), s, font=f, fill=fill, anchor=anchor)


def arrow(d, pts, color, width, head=14, shadow=None):
    pts = np.asarray(pts, float)
    if shadow:
        d.line(P(pts), fill=shadow, width=int((width + 4) * SS), joint="curve")
    d.line(P(pts), fill=color, width=int(width * SS), joint="curve")
    tip, prev = pts[-1], pts[-4]
    v = (tip - prev) / (np.linalg.norm(tip - prev) + 1e-9)
    n = np.array([-v[1], v[0]])
    tri = [tip + v * head * 0.35, tip - v * head + n * head * 0.62, tip - v * head - n * head * 0.62]
    if shadow:
        d.polygon(P([tip + v * head * 0.55, tip - v * (head + 3) + n * (head * 0.62 + 3),
                     tip - v * (head + 3) - n * (head * 0.62 + 3)]), fill=shadow)
    d.polygon(P(tri), fill=color)


def draw_arrows(cv, scene, color, width=4, shadow=(0, 0, 0, 90)):
    im, d = cv.layer()
    for pts in scene["arcs"] + scene["strips"]:
        arrow(d, pts, color, width, shadow=shadow)


def net(d, origin, cell, gap, state, face_gap=None, shape="rounded", radius=None,
        stroke=None, dim_unknown=None):
    """Draw the cube net (U / L F R B / D) with its top-left at origin."""
    face_gap = face_gap if face_gap is not None else gap * 3
    fpx = 3 * cell + 2 * gap
    pos = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
    for f, (cx, cy) in pos.items():
        fx = origin[0] + cx * (fpx + face_gap)
        fy = origin[1] + cy * (fpx + face_gap)
        for i in range(9):
            r, c = divmod(i, 3)
            x, y = fx + c * (cell + gap), fy + r * (cell + gap)
            col = APPLE[state[9 * C.FACES.index(f) + i]]
            box = (x * SS, y * SS, (x + cell) * SS, (y + cell) * SS)
            if shape == "dot":
                d.ellipse(box, fill=col)
            else:
                d.rounded_rectangle(box, (radius if radius is not None else cell * 0.22) * SS, fill=col,
                                    outline=stroke, width=SS if stroke else 0)
    return 4 * fpx + 3 * face_gap, 3 * fpx + 2 * face_gap


def net_size(cell, gap, face_gap=None):
    face_gap = face_gap if face_gap is not None else gap * 3
    fpx = 3 * cell + 2 * gap
    return 4 * fpx + 3 * face_gap, 3 * fpx + 2 * face_gap


def rotate_icon(d, center, r, color, width=2.2, half=False):
    """A circular-arrow glyph (like SF Symbols arrow.clockwise)."""
    cx, cy = center
    t = np.radians(np.linspace(-60, 230, 40))
    pts = np.column_stack([cx + r * np.cos(t), cy + r * np.sin(t)])
    arrow(d, pts, color, width, head=r * 0.75)


def describe(move):
    face = C.CENTER_COLOR[move[0]].capitalize()
    turn = {"": "clockwise", "'": "counter-clockwise", "2": "half turn"}[move[1:]]
    return face, turn


# ---------------------------------------------------------------- the six styles

def style_glass(scene):
    """1 - Glass: visionOS-like frosted capsules, white glyphs, nothing on the stickers."""
    cv = Canvas(scene["rgb"])
    face, turn = describe(scene["move"])
    # top capsule
    w, h = 470, 64
    x0, y0 = (cv.W - w) / 2, 26
    cv.frosted((x0, y0, x0 + w, y0 + h), 32, tint=(40, 40, 44), alpha=0.5)
    nw, nh = net_size(15, 3)
    bx0, by0 = cv.W - nw - 62, cv.H - nh - 62
    cv.frosted((bx0 - 22, by0 - 46, bx0 + nw + 22, by0 + nh + 22), 26, tint=(40, 40, 44), alpha=0.5)
    draw_arrows(cv, scene, (255, 255, 255, 245), width=4.5, shadow=(0, 0, 0, 70))
    im, d = cv.layer()
    rotate_icon(d, (x0 + 40, y0 + h / 2), 13, (255, 255, 255, 255))
    text(d, (x0 + 68, y0 + 13), f"{face} face", font("semibold", 19), (255, 255, 255, 255))
    text(d, (x0 + 68, y0 + 37), f"{turn}  ·  {scene['move']}", font("regular", 15), (235, 235, 245, 180))
    text(d, (x0 + w - 26, y0 + h / 2), "1 of 6", font("regular", 15), (235, 235, 245, 160), anchor="rm")
    text(d, (bx0, by0 - 34), "Cube", font("semibold", 15), (255, 255, 255, 235))
    text(d, (bx0 + nw, by0 - 34), "54 / 54", font("regular", 14), (235, 235, 245, 150), anchor="ra")
    net(d, (bx0, by0), 15, 3, scene["state"])
    cv.finish(OUT / "1_glass.png")


def style_island(scene):
    """2 - Island: a black Dynamic-Island pill, system blue, small dots on the stickers."""
    cv = Canvas(scene["rgb"])
    face, turn = describe(scene["move"])
    draw_arrows(cv, scene, (10, 132, 255, 255), width=5, shadow=(255, 255, 255, 120))
    im, d = cv.layer()
    for s in scene["stickers"]:
        cx, cy = s["center"]
        d.ellipse(((cx - 3) * SS, (cy - 3) * SS, (cx + 3) * SS, (cy + 3) * SS), fill=(255, 255, 255, 200))
    w, h = 400, 54
    x0, y0 = (cv.W - w) / 2, 20
    d.rounded_rectangle((x0 * SS, y0 * SS, (x0 + w) * SS, (y0 + h) * SS), h / 2 * SS, fill=(0, 0, 0, 255))
    d.ellipse(((x0 + 14) * SS, (y0 + 11) * SS, (x0 + 46) * SS, (y0 + 43) * SS), fill=(10, 132, 255, 255))
    rotate_icon(d, (x0 + 30, y0 + h / 2), 8, (255, 255, 255, 255), width=2)
    text(d, (x0 + 60, y0 + h / 2), f"Turn {face.lower()} face", font("semibold", 17), (255, 255, 255, 255), anchor="lm")
    text(d, (x0 + w - 20, y0 + h / 2), scene["move"], font("semibold", 22), (10, 132, 255, 255), anchor="rm")
    # progress under the pill
    for i in range(6):
        cx = cv.W / 2 - 50 + i * 20
        col = (255, 255, 255, 230) if i == 0 else (255, 255, 255, 90)
        d.ellipse(((cx - 3.5) * SS, (y0 + h + 14) * SS, (cx + 3.5) * SS, (y0 + h + 21) * SS), fill=col)
    # floating net, no panel, soft shadow
    nw, nh = net_size(13, 2.5)
    ox, oy = cv.W - nw - 40, cv.H - nh - 40
    sh, sd = cv.layer()
    net(sd, (ox + 2, oy + 3), 13, 2.5, scene["state"])
    for k in range(len(cv.layers)):
        pass
    cv.layers[-1] = sh.filter(ImageFilter.GaussianBlur(6 * SS)).point(lambda v: v)  # shadow layer
    arr = np.asarray(cv.layers[-1]).copy()
    arr[..., :3] = 0
    arr[..., 3] = (arr[..., 3] * 0.55).astype(np.uint8)
    cv.layers[-1] = Image.fromarray(arr, "RGBA")
    im2, d2 = cv.layer()
    net(d2, (ox, oy), 13, 2.5, scene["state"])
    cv.finish(OUT / "2_island.png")


def style_bottom_bar(scene):
    """3 - Bottom bar: one translucent bar along the bottom, big notation, warm yellow accent."""
    cv = Canvas(scene["rgb"])
    face, turn = describe(scene["move"])
    bar_h = 128
    cv.frosted((0, cv.H - bar_h, cv.W, cv.H), 0, tint=(18, 18, 20), alpha=0.62, blur=24)
    draw_arrows(cv, scene, (255, 214, 10, 255), width=4.5, shadow=(0, 0, 0, 110))
    im, d = cv.layer()
    y = cv.H - bar_h
    for s in scene["stickers"]:
        if s["quad"] is not None and s["quad"][:, 1].max() < y - 2:      # keep hairlines off the bar
            d.line(P(list(s["quad"]) + [s["quad"][0]]), fill=(255, 255, 255, 90), width=1 * SS)
    d.line((0, y * SS, cv.W * SS, y * SS), fill=(255, 255, 255, 40), width=SS)
    text(d, (48, y + 26), "STEP 1 OF 6", font("semibold", 13), (235, 235, 245, 140))
    text(d, (48, y + 46), scene["move"], font("semibold", 50), (255, 214, 10, 255))
    text(d, (150, y + 56), f"{face} face", font("semibold", 22), (255, 255, 255, 255))
    text(d, (150, y + 86), turn.capitalize(), font("regular", 17), (235, 235, 245, 170))
    # upcoming moves
    x = 470
    text(d, (x, y + 26), "NEXT", font("semibold", 13), (235, 235, 245, 140))
    for i, m in enumerate(scene["plan"][1:4]):
        text(d, (x + i * 70, y + 52), m, font("regular", 26), (255, 255, 255, 200 - i * 50))
    # progress bar
    d.rounded_rectangle((470 * SS, (y + 98) * SS, 760 * SS, (y + 102) * SS), 2 * SS, fill=(255, 255, 255, 50))
    d.rounded_rectangle((470 * SS, (y + 98) * SS, 518 * SS, (y + 102) * SS), 2 * SS, fill=(255, 214, 10, 255))
    nw, nh = net_size(9.5, 2, 6)
    net(d, (cv.W - nw - 48, y + (bar_h - nh) / 2), 9.5, 2, scene["state"], face_gap=6, radius=2)
    cv.finish(OUT / "3_bottom_bar.png")


def style_light(scene):
    """4 - Light: white cards with soft shadows and dark text, hairline sticker outlines."""
    cv = Canvas(scene["rgb"])
    face, turn = describe(scene["move"])
    draw_arrows(cv, scene, (255, 255, 255, 255), width=5, shadow=(0, 0, 0, 120))
    im, d = cv.layer()
    for s in scene["stickers"]:
        if s["quad"] is not None:
            d.line(P(list(s["quad"]) + [s["quad"][0]]), fill=(255, 255, 255, 170), width=int(1.2 * SS))
    # card shadows
    sh, sd = cv.layer()
    cards = [(32, 30, 392, 150)]
    nw, nh = net_size(14, 3)
    cards.append((cv.W - nw - 72, cv.H - nh - 98, cv.W - 32, cv.H - 32))
    for (x0, y0, x1, y1) in cards:
        sd.rounded_rectangle((x0 * SS, (y0 + 6) * SS, x1 * SS, (y1 + 6) * SS), 22 * SS, fill=(0, 0, 0, 90))
    blurred = sh.filter(ImageFilter.GaussianBlur(14 * SS))
    cv.layers[-1] = blurred
    cl, cd = cv.layer()
    for (x0, y0, x1, y1) in cards:
        cd.rounded_rectangle((x0 * SS, y0 * SS, x1 * SS, y1 * SS), 22 * SS, fill=(250, 250, 252, 238))
    x0, y0 = cards[0][:2]
    text(cd, (x0 + 24, y0 + 20), "STEP 1 OF 6", font("semibold", 12), (60, 60, 67, 150))
    text(cd, (x0 + 24, y0 + 40), f"Turn the {face.lower()} face", font("semibold", 24), (28, 28, 30, 255))
    text(cd, (x0 + 24, y0 + 74), f"{turn.capitalize()}  ·  {scene['move']}", font("regular", 16), (60, 60, 67, 170))
    bar_y = y0 + 104
    cd.rounded_rectangle(((x0 + 24) * SS, bar_y * SS, (cards[0][2] - 24) * SS, (bar_y + 4) * SS),
                         2 * SS, fill=(60, 60, 67, 40))
    cd.rounded_rectangle(((x0 + 24) * SS, bar_y * SS, (x0 + 24 + 52) * SS, (bar_y + 4) * SS), 2 * SS,
                         fill=(0, 122, 255, 255))
    bx0, by0 = cards[1][0] + 20, cards[1][1] + 46
    text(cd, (bx0, cards[1][1] + 18), "Cube", font("semibold", 15), (28, 28, 30, 255))
    text(cd, (cards[1][2] - 20, cards[1][1] + 18), "54 of 54 seen", font("regular", 13), (60, 60, 67, 150), anchor="ra")
    net(cd, (bx0, by0), 14, 3, scene["state"], stroke=(0, 0, 0, 30))
    cv.finish(OUT / "4_light_cards.png")


def style_sidebar(scene):
    """5 - Sidebar: macOS-style translucent sidebar with the move list and the net; teal accent."""
    cv = Canvas(scene["rgb"])
    face, turn = describe(scene["move"])
    sw = 300
    cv.frosted((cv.W - sw, 0, cv.W, cv.H), 0, tint=(24, 24, 26), alpha=0.68, blur=30)
    teal = (100, 210, 255, 255)
    draw_arrows(cv, scene, teal, width=4.5, shadow=(0, 0, 0, 110))
    im, d = cv.layer()
    for s in scene["stickers"]:
        if s["quad"] is not None:
            for (x, y) in s["quad"]:
                d.ellipse(((x - 2.2) * SS, (y - 2.2) * SS, (x + 2.2) * SS, (y + 2.2) * SS), fill=(255, 255, 255, 190))
    x0 = cv.W - sw + 28
    d.line(((cv.W - sw) * SS, 0, (cv.W - sw) * SS, cv.H * SS), fill=(255, 255, 255, 30), width=SS)
    text(d, (x0, 34), "Solve", font("bold", 26), (255, 255, 255, 255))
    text(d, (x0, 72), "6 moves", font("regular", 15), (235, 235, 245, 150))
    for i, m in enumerate(scene["plan"]):
        y = 118 + i * 46
        if i == 0:
            d.rounded_rectangle(((x0 - 12) * SS, (y - 8) * SS, (cv.W - 16) * SS, (y + 34) * SS), 10 * SS,
                                fill=(100, 210, 255, 40))
        f_, t_ = describe(m)
        col = (255, 255, 255, 255) if i == 0 else (235, 235, 245, 120)
        text(d, (x0, y), m, font("semibold", 19), teal if i == 0 else col)
        text(d, (x0 + 52, y + 2), f"{f_} · {t_}", font("regular", 15), col)
    nw, nh = net_size(12.5, 2.5)
    text(d, (x0, cv.H - nh - 62), "CUBE", font("semibold", 12), (235, 235, 245, 140))
    net(d, (x0, cv.H - nh - 36), 12.5, 2.5, scene["state"])
    cv.finish(OUT / "5_sidebar.png")


def style_type(scene):
    """6 - Typographic: no panels, large light type over a soft vignette, dot net, Apple pink."""
    cv = Canvas(scene["rgb"])
    cv.darken(0.55)
    face, turn = describe(scene["move"])
    pink = (255, 55, 95, 255)
    draw_arrows(cv, scene, pink, width=4, shadow=(255, 255, 255, 140))
    im, d = cv.layer()
    text(d, (52, 34), scene["move"], font("light", 96), (255, 255, 255, 255))
    text(d, (56, 150), f"{face} face, {turn}", font("regular", 21), (255, 255, 255, 220))
    text(d, (56, 182), "Step 1 of 6", font("regular", 15), (255, 255, 255, 140))
    nw, nh = net_size(9, 4, 10)
    ox, oy = cv.W - nw - 52, cv.H - nh - 52
    net(d, (ox, oy), 9, 4, scene["state"], face_gap=10, shape="dot")
    text(d, (ox + nw, oy - 26), "All 54 stickers tracked", font("regular", 13), (255, 255, 255, 150), anchor="ra")
    cv.finish(OUT / "6_typographic.png")


if __name__ == "__main__":
    scene = build_scene()
    print(f"{len(scene['stickers'])} stickers, {len(scene['arcs'])} face arrow(s), {len(scene['strips'])} strip arrows")
    for fn in (style_glass, style_island, style_bottom_bar, style_light, style_sidebar, style_type):
        fn(scene)
        print("wrote", fn.__doc__.split(":")[0].strip())
