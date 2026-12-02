"""Step 2a: find sticker candidates anywhere in the frame.

A sticker is a bright, compact region completely enclosed by the cube's black plastic.
Thresholding brightness separates stickers from the body; each separate bright blob of
sticker size and shape becomes a candidate. Square stickers get four refined corners
(line fits on each side, so the rounded sticker corners don't pull them inward); the round
center stickers on this cube are recorded as ellipses.
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from . import colors


@dataclass
class DetectParams:
    dark_thresh: int = 30          # V below this counts as black plastic (plastic 9-12; green
                                   # and blue stickers in shadow drop to 41-61)
    local_ratio: float = 0.75      # ...and so does V below this fraction of the local mean
    local_win: int = 15            # window for the local mean (px)
    edge_thresh: float = 45        # Lab gradient above this separates regions (0 = off)
    min_area: int = 120            # px^2; a sticker ~1.5 m away is still > this
    max_area_frac: float = 0.04    # of the frame; rejects walls, hands, screens
    min_solidity: float = 0.85     # area / convex hull area
    max_aspect: float = 4.0        # longest / shortest quad side (steep perspective)
    open_kernel: int = 3           # morphological opening to cut thin bright bridges


@dataclass(eq=False)          # compare by identity; fields hold numpy arrays
class Sticker:
    center: np.ndarray             # (2,) float pixel coordinates
    area: float
    round: bool                    # True for the circular center stickers
    quad: np.ndarray | None        # (4, 2) corners, clockwise from the top-most-left; None if round
    ellipse: tuple | None          # cv2.fitEllipse result for round stickers
    contour: np.ndarray = field(repr=False)
    hsv: tuple = (0.0, 0.0, 0.0)
    color: str | None = None
    confidence: float = 0.0


def order_clockwise(pts):
    """Order 4 points clockwise (image coordinates, y down) starting at the one nearest top-left."""
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]
    start = np.argmin(pts[:, 0] + pts[:, 1])
    return np.roll(pts, -start, axis=0)


def fit_quad(contour):
    """Approximate a contour's convex hull by 4 vertices, or None."""
    hull = cv2.convexHull(contour)
    peri = cv2.arcLength(hull, True)
    for eps in np.linspace(0.02, 0.12, 11):
        approx = cv2.approxPolyDP(hull, eps * peri, True)
        if len(approx) == 4:
            return approx.reshape(4, 2).astype(np.float64)
        if len(approx) < 4:
            return None
    return None


def refine_quad(contour, quad):
    """Fit a line to the contour points along each side and intersect neighbouring lines.
    Gives true corners even when the sticker's corners are rounded."""
    pts = contour.reshape(-1, 2).astype(np.float64)
    AB = np.roll(quad, -1, axis=0) - quad                      # (4, 2) side vectors
    L = np.linalg.norm(AB, axis=1)
    if L.min() < 1e-6:
        return quad
    rel = pts[None, :, :] - quad[:, None, :]                   # (4, N, 2)
    t = np.einsum("snd,sd->sn", rel, AB) / (L * L)[:, None]
    dist = np.abs(AB[:, None, 0] * rel[..., 1] - AB[:, None, 1] * rel[..., 0]) / L[:, None]
    # Middle 70% of each side, close to the line: excludes the rounded corners.
    keep = (t > 0.15) & (t < 0.85) & (dist < np.maximum(2.0, 0.08 * L)[:, None])
    sides = []
    for i in range(4):
        sel = pts[keep[i]]
        if len(sel) < 3:
            return quad
        vx, vy, x0, y0 = cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        sides.append((np.array([x0, y0]), np.array([vx, vy])))
    out = []
    for i in range(4):
        (p1, d1), (p2, d2) = sides[i - 1], sides[i]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            return quad
        s, _ = np.linalg.solve(A, p2 - p1)
        out.append(p1 + s * d1)
    out = np.array(out)
    # Guard against a bad fit moving corners far away.
    if np.max(np.linalg.norm(out - quad, axis=1)) > 0.25 * np.sqrt(cv2.contourArea(quad.astype(np.float32))):
        return quad
    return out


def sample_color(hsv, contour):
    """Mean HSV inside the sticker, eroded away from the black border and edge blur.
    Works on the contour's bounding box only (a full-frame mask per sticker is slow)."""
    x, y, w, h = cv2.boundingRect(contour)
    full = np.zeros((h, w), np.uint8)
    cv2.drawContours(full, [contour - (x, y)], -1, 255, -1)
    r = max(1, int(0.2 * np.sqrt(cv2.contourArea(contour))))
    mask = cv2.erode(full, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
    roi = hsv[y:y + h, x:x + w]
    pix = roi[mask > 0]
    if len(pix) < 5:
        pix = roi[full > 0]
    return colors.mean_hsv(pix)


def color_gradient(bgr):
    """Max Sobel gradient magnitude over the Lab channels (wall texture: 99% < 54;
    sticker/background boundaries: hundreds)."""
    lab = cv2.cvtColor(cv2.GaussianBlur(bgr, (3, 3), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
    g = np.zeros(bgr.shape[:2], np.float32)
    for c in range(3):
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3)
        np.maximum(g, cv2.magnitude(gx, gy), out=g)
    return g


USE_GPU = cv2.ocl.haveOpenCL()       # Intel Arc via OpenCL; identical results, ~10x faster
cv2.ocl.setUseOpenCL(USE_GPU)


def bright_mask(hsv, params, bgr=None):
    """Pixels that could belong to a sticker (white = maybe sticker, black = plastic/edge)."""
    if USE_GPU and bgr is not None:
        return _bright_mask_gpu(hsv, params, bgr)
    return _bright_mask_cpu(hsv, params, bgr)


def _bright_mask_gpu(hsv, params, bgr):
    """Same tests as _bright_mask_cpu, run on the GPU with one download at the end."""
    v = cv2.UMat(np.ascontiguousarray(hsv[..., 2]))
    local = cv2.blur(v, (params.local_win, params.local_win))
    v32 = cv2.multiply(v, 1.0, dtype=cv2.CV_32F)
    mask = cv2.bitwise_and(cv2.compare(v, params.dark_thresh, cv2.CMP_GT),
                           cv2.compare(v32, cv2.multiply(local, params.local_ratio, dtype=cv2.CV_32F),
                                       cv2.CMP_GT))
    if params.edge_thresh:
        lab = cv2.cvtColor(cv2.GaussianBlur(cv2.UMat(bgr), (3, 3), 0), cv2.COLOR_BGR2LAB)
        g = None
        for ch in cv2.split(lab):
            m = cv2.magnitude(cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3))
            g = m if g is None else cv2.max(g, m)
        mask = cv2.bitwise_and(mask, cv2.compare(g, float(params.edge_thresh), cv2.CMP_LT))
    if params.open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (params.open_kernel, params.open_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask.get()


def _bright_mask_cpu(hsv, params, bgr=None):
    v = hsv[..., 2]
    # Absolute test catches the cube body; the local test catches thin black borders that
    # catch some light (e.g. the far edge of a face seen at a steep angle), which are still
    # much darker than the stickers and wall right next to them.
    local = cv2.blur(v, (params.local_win, params.local_win)).astype(np.float32)
    mask = (v > params.dark_thresh) & (v > params.local_ratio * local)
    if params.edge_thresh:
        # Strong color edges also separate regions: where a face is seen almost edge-on,
        # its black rim nearly vanishes but the sticker-to-background color jump remains.
        if bgr is None:
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        mask &= color_gradient(bgr) < params.edge_thresh
    mask = mask.astype(np.uint8) * 255
    if params.open_kernel > 1:
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (params.open_kernel, params.open_kernel))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def detect_stickers(bgr, params=None):
    """Return (stickers, bright_mask)."""
    params = params or DetectParams()
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = bright_mask(hsv, params, bgr)

    # RETR_CCOMP puts the outer boundary of every bright blob at the top level, including
    # stickers sitting inside the "hole" the black cube makes in the bright background.
    contours, hier = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return [], mask
    max_area = params.max_area_frac * w * h
    out = []
    for cnt, hrow in zip(contours, hier[0]):
        if hrow[3] != -1:                      # a hole, not a blob
            continue
        area = cv2.contourArea(cnt)
        if not params.min_area <= area <= max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        if x <= 1 or y <= 1 or x + bw >= w - 1 or y + bh >= h - 1:
            continue                           # cut off by the frame edge
        hull_area = cv2.contourArea(cv2.convexHull(cnt))
        if hull_area <= 0 or area / hull_area < params.min_solidity:
            continue

        quad = fit_quad(cnt)
        quad_fill = area / cv2.contourArea(quad.astype(np.float32)) if quad is not None else 0
        ellipse = cv2.fitEllipse(cnt) if len(cnt) >= 5 else None
        ell_fill = area / (np.pi * ellipse[1][0] * ellipse[1][1] / 4) if ellipse else 0

        # Measured on this cube: the round centers fill their fitted ellipse 0.99-1.00 (and
        # overfill an inscribed quad ~1.5x); square and curved-edge stickers fill their ellipse
        # only 0.91-0.96 and their 4-vertex polygon 1.05-1.21x.
        is_round = ellipse is not None and 0.975 < ell_fill < 1.03 and quad_fill > 1.3 \
            and min(ellipse[1]) / max(ellipse[1]) > 0.12
        is_square = not is_round and quad is not None and 0.88 < quad_fill < 1.32
        if is_square:
            quad = order_clockwise(refine_quad(cnt, quad))
            sides = np.linalg.norm(quad - np.roll(quad, -1, axis=0), axis=1)
            if sides.max() / max(sides.min(), 1e-6) > params.max_aspect:
                continue
            m = cv2.moments(quad.astype(np.float32))
            center = np.array([m["m10"] / m["m00"], m["m01"] / m["m00"]])
            st = Sticker(center, area, False, quad, None, cnt)
        elif is_round:
            st = Sticker(np.array(ellipse[0], np.float64), area, True, None, ellipse, cnt)
        else:
            continue
        st.hsv = sample_color(hsv, cnt)
        st.color, st.confidence = colors.classify(*st.hsv)
        out.append(st)
    return out, mask


def draw_stickers(img, stickers, labels=True):
    for st in stickers:
        col = colors.BGR[st.color]
        if st.round:
            cv2.ellipse(img, st.ellipse, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.ellipse(img, st.ellipse, col, 2, cv2.LINE_AA)
        else:
            q = st.quad.astype(np.int32)
            cv2.polylines(img, [q], True, (0, 0, 0), 4, cv2.LINE_AA)
            cv2.polylines(img, [q], True, col, 2, cv2.LINE_AA)
            for p in q:
                cv2.circle(img, tuple(int(v) for v in p), 2, (255, 0, 255), -1, cv2.LINE_AA)
        if labels:
            c = tuple(int(v) for v in st.center)
            text = f"{st.color[0].upper()}{'o' if st.round else ''}"
            cv2.putText(img, text, (c[0] - 6, c[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 1, cv2.LINE_AA)
    return img
