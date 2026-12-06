# AR Rubik's Cube Tutor

A Python app that watches a real Rubik's cube through a webcam, works out its state,
and coaches the user through solving it with on-screen overlays.

## Environment

- Windows 11, Python 3.12, Logitech C922 Pro Stream webcam.
- Virtual env in `.venv/` — run things with `.venv\Scripts\python.exe <script>`.
- Dependencies are pinned in `requirements.txt`; add new ones there.
- `kociemba` can't be pip-installed here (its C extension needs MSVC Build Tools). Only its
  pure-Python fallback is installed: `kociemba/__init__.py` + `kociemba/pykociemba/` from the
  PyPI 1.2.1 sdist copied into `.venv/Lib/site-packages/kociemba/` (GPLv2). Solves take
  ~0.5–3 s, so the app solves on a background thread. To reinstall: download the sdist and
  copy those two parts again (or install MSVC Build Tools and `pip install kociemba`).
- Open the camera with `cv2.VideoCapture(index, cv2.CAP_DSHOW)` at 1280×720.
  DirectShow is the backend that honours manual exposure / focus / white balance on the C922.

## Conventions

- Color classification depends on stable lighting: **always lock** autofocus, auto exposure
  and auto white balance, and use fixed values. Never re-enable auto modes silently.
- Camera settings that have been tuned live in `camera_settings.json` (written by `preview.py`)
  and should be loaded by every later script so all steps see the same image.
- Keep each roadmap step runnable on its own (a script or a module with a `__main__`).
- Face/sticker order for the solver follows kociemba's facelet string: U R F D L B, 9 stickers
  each, read left-to-right, top-to-bottom.

## Camera gotchas (found in step 1)

- Three cameras on this PC; the C922 is DirectShow index **1** (index 0 is the laptop camera,
  which has no focus control). `preview.py` auto-detects and stores `camera_index`.
- MJPG + 1280×720 must be passed as **open-time params** to `cv2.VideoCapture(idx, CAP_DSHOW,
  params)`. Setting the size after opening drops the camera to YUY2 at 10 fps.
- OpenCV 5's `putText` font doesn't line up a thick outline with thin text; draw text once on a
  dark panel instead.

## Physical cube

- Cube edge **56 mm**; cubie pitch 56/3 ≈ 18.67 mm; each sticker **15 mm** square (≈1.8 mm
  black border around each sticker within its cubie). Use these for solvePnP model points and
  for the 3×3×3 wireframe overlay.
- Sticker shapes on this cube: corners square, **edge stickers have one curved side that faces
  the face center** (bulge 3–15% of side length vs < 1.5% for corners), centers are round.
- Detected sticker outlines fit best as **13.75 mm** (the color-edge cut trims ~1–2 px), so
  model detected corners at that size (`faces.DETECTED_MM`); physical size stays 15 mm.
- Camera intrinsics come from `calibrate.py` → `camera_intrinsics.json` (screen checkerboard,
  valid only for the locked focus in `camera_settings.json`).

## Measured sticker colors (exposure -5, gain 128, focus 40, WB 4300 K, room lamp)

OpenCV HSV, H 0–179. Hue spread within a sticker is < 2.

| Color  | H            | S       | V       |
|--------|--------------|---------|---------|
| White  | 3–5 (pink tint) | 38–73 | 132–191 |
| Yellow | ~20          | 157–169 | 149–156 |
| Orange | 9–11         | 209–221 | 160–185 |
| Red    | 0 / 180 (wraps) | 230–233 | 147–166 |
| Green  | 65–68        | 121–159 | 58–125  |
| Blue   | 104–112      | 127–230 | 41–108  |
| Black plastic | —     | —       | 9–12    |

- Use a circular mean for hue (red wraps). Separate red/orange by hue, white from the rest by S.
- White moved from S 38 / V 186 to S 70 / V 138 just by changing how the cube was held, so
  step 2 should normalize each face against its white or a known center, not fixed thresholds.
- Green and blue are dark even when lit (V ~100) and drop to V 41–61 on faces turned away from
  the lamp, so the black-plastic cutoff must stay low (30). In deep shadow saturation becomes
  unreliable (a dark green read as white), and orange drifts toward red hue (H 5–6), so
  per-face normalisation in 2e matters.
- White vs shadowed green/blue: white reads H 0–10/170–180 (pink tint), S 35–108; a shadowed
  green center read H 64, S 108. So white = S < 60, or S < 110 *and* hue within 20 of white's
  tint (`colors.classify`). A wrong center color misnames a whole face, so this matters.

## Roadmap

Goal: no fixed placement. The app finds a cube anywhere in view, at any angle, builds whatever
it can see (1–3 faces, up to 27 of the 54 stickers), and fills in the rest as the cube is turned.
A live **cube net** (unfolded cube) in a corner of the video shows every sticker that is known
and greys out the ones not yet seen, so it's obvious which face to show next.

1. **Live preview with locked camera settings** — `preview.py` (done). Camera calibration via a
   screen checkerboard — `calibrate.py` → `camera_intrinsics.json` (done, RMS 0.42 px).
2. **Cube perception from any view** — `live.py` + `cube_vision/`:
   - **2a. Sticker detection anywhere** — find sticker candidates (bright quads enclosed by
     black plastic; the centers on this cube are round), outline them, rough color label.
     Show the cube net panel in the corner (centers known, everything else unknown). (done)
   - **2b. Group into faces** — stickers sharing edge directions and lying on an 18.67 mm lattice
     form a face; assign each a row/column (round center + face edges + neighbouring faces
     resolve offsets for partly seen faces). (done) — `cube_vision/faces.py`: faces grow
     from a seed pair by refitting the face homography and attaching stickers that match both
     the predicted cell and its corners; sanity checks drop non-convex/mis-sized fits and
     overlapping faces. Display: sticker outlines, pink corner dots and row/col labels only —
     **no wireframe** (user decision); the fitted grids are a debug toggle (`g`).
   - **2c. Face identity and orientation** (done) — `cube_vision/orient.py` + `cube.py`
     (facelet numbering, adjacency, pieces). Center color names the face (U R F D L B).
     Rotation: when two faces are visible together, the edge they share (nearest outline sides)
     must match the color scheme's adjacency (e.g. U meets F along F's top row), which fixes
     each face's rotation into canonical net order. A lone face's rotation is left open until
     the known state (2d) disambiguates it. No 3D pose needed for this; `solvePnP` stays
     available if a later step needs true 3D (intrinsics are calibrated). Checked on all
     snapshots: 16 multi-face views oriented, 0 of 58 cross-edge pieces impossible.
   - **2d. Scanning phase (persistent state)** (done) — `cube_vision/scan.py`: phase 1
     assumes no moves. Every frame votes per facelet (confidence-weighted); known = weight ≥ 2
     and leading color ≥ 70 %. Lone faces are rotated by matching known stickers (ambiguous on
     symmetric patterns, e.g. the checkerboard, so they wait for a second face). When all 54
     are known, `legality()` checks counts, real pieces, corner twist, edge flip and
     permutation parity. Faces are labelled with color names (user preference), not letters.
     Replay of the 213xxx/214xxx snapshots: 54/54 known, 0 disputed, legal checkerboard.
   - **2e. Move inference from state changes** ← *current* (user's idea; phase 2 after a
     complete scan) — `cube_vision/tracker.py`; the 18 face turns are facelet permutations in
     `cube.py` (derived from 3D geometry, verified). Each frame votes for the best-fitting
     candidate states; commit after 3 votes. Only edge-oriented faces feed it (a lone face's
     rotation would be guessed from the state that just changed). Simulation: 1 move 299/300,
     2 moves 100/100, 3 moves 50/50, 30-move run 30/30, garbage frames never commit; real
     no-move snapshots: no false moves. State saved to `cube_state.json`; `l` reloads it.
     **One move between clear views only (user decision)**: 18 candidates, so chance fits are
     rare. Multi-move search (2–3 turns) was tried and removed: with few visible stickers some
     sequence always fits by chance and errors snowballed in live use. Rotation memory +
     lone faces scored under all 4 rotations; misread excused only with evidence (exact fit
     below 12 stickers or unknown rotation; 1 for 12–23; 2 for 24+); votes persist across
     frames that don't show the change (a frame prunes only candidates it contradicts);
     repair from the pre-commit state; `z` undoes. Stress sim (20 moves, mostly single-face
     views): 0 % misreads 100/100, 5 % 94/100 with 0 wrong commits, no false moves.
     Design — assume few moves happen between
     clear observations. When the faces read differently from the known state, search the moves
     that explain it: the 18 single turns first, then 2-move sequences (~300 candidates; 3 is
     ~5k, still cheap). Score each candidate state against all visible stickers (with color
     confidences). If several fit, keep them all as hypotheses and prune as more of the cube is
     seen. Frames where faces aren't flat grids (mid-turn) are ignored; only settled views are
     compared. This also confirms solver moves in step 4.
3. **Validate and solve** (built) — legality checks in `scan.py`; `cube_vision/solver.py`
   solves with kociemba (verified: solutions replayed through `cube.MOVES` solve the cube, so
   the facelet conventions match). `Guide` tracks progress: same move → advance; same face,
   other amount → the remainder (wanted R2, did R → R; wanted R, did R' → R2); other face →
   insert its inverse ("undo it first"). Repaired/ambiguous detections and `z` re-solve; `n`
   re-solves manually.
4. **Move guidance** ← *current* (built, needs live testing) — `cube_vision/arrows.py`:
   hot-pink curved arrow around the center of the face to turn (if visible), straight arrows
   along the moving strip on each visible neighbouring face (direction from the move
   permutation), "2" for half turns; if none of those faces is visible the status line says
   which face to show. Confirmed by the tracker before advancing. The expected move is passed to the
   tracker and tested on its own first (1 candidate, so 1 misread is excused even on one face
   and 2 votes confirm it). Guided-solve sim with 20 % wrong moves: confirm in median 2 frames
   (was 4), 0 wrong commits, 0 false confirmations with no move made. A confirmed planned move
   flashes the top capsule green; the next move is always drawn thin on the cube net.
   **Partial views confirm the planned move** (`Tracker._check_expected`, runs before the
   6-sticker gate): >= 3 stickers; with < 6, at least 2 changed stickers must show their new
   colors (one more if only rotation-unknown faces are visible); no contradiction (1 misread
   excused from 8 stickers); 2 votes; small views also prune votes they contradict. Loose
   stickers (not grouped into a face this frame) are placed on the grid of a face seen
   < 0.2 s ago (`RotationMemory.stray_observations`), whose grid is moved with the cube's
   motion measured from faces visible in both frames; with no such anchor, or faces that
   disagree (cube rotating), nothing is placed, and a face needs >= 2 placed stickers. These
   only feed the expected-move check. Tests: loose-sticker placement 492/492 correct for
   slides up to 2 sticker pitches with anchors, 0 placed without; partial-view sim: 6+
   stickers confirm in ~3 frames, 4 in ~5, 3 in ~7; 0 false confirmations with no move
   made; 2 wrong confirmations in ~640 different-move cases (the other move matched on every
   visible sticker; repair fixes it); guided-solve sim 120/120 solved, 0 wrong, median 2
   frames (unchanged).
   **Arrows show sooner** (`live.arrow_faces`, display only): the curved arrow needs no
   rotation, so it shows on a lone face at once; a lone neighbouring face is rotated by
   matching the known state or the state after the planned move (`rot_from_states`, min
   score 3, lead 3: sim 4000 lone views, 73 % oriented, 0 wrong); a face that drops out keeps
   its arrows on its dead-reckoned grid for 0.25 s (0.1 s if the motion isn't anchored).
   A face whose center wasn't recognised (thumb over it, so no round center and no name) is
   named the same way (`name_from_states`: letters x rotations, lead 3; limited to the color
   of any sticker in its center cell, never a face in view or opposite one). Sim, 5 % misreads:
   0 wrong in 18000 views; named 57-80 % with a center color, 23-80 % without (3-8 stickers).
   **Covered centers also confirm moves** (common grip: right thumb over the center and the
   bottom-right stickers while turning the top): `RotationMemory.name_unnamed` names a face
   with no recognised center by where a face out of view was last seen (its dead-reckoned
   grid, all 4 rotations, same shift/margin as rotation memory), and `live.colors_fit` must
   accept its colors against the state or the state after the planned move (1 misread from
   6). Geometry picks the placement, so the colors don't confirm themselves. These faces
   then feed the tracker like any oriented face. Sim (6 of 8 stickers, 5 % misreads): 297/300
   planned moves confirmed, median 2 frames, 0 false with no move; a different face swung
   into the spot was misnamed in 5/4800 frames, 0 false moves.
5. ~~Claude API assist~~ — dropped (user decision): network calls would slow the tutor down.

## Interface (user-chosen from design_mockups/, 2026-12-05)

- `cube_vision/ui.py`; Pillow renders anti-aliased Segoe UI text into cached RGBA sprites,
  re-rendered only when content changes. Frosted panels blur a small copy.
- **Drawn at the screen's real resolution**: the laptop screen is 2880×1800 at 200 %, so a
  1280×720 window was bitmap-stretched 2× by Windows and looked blurry. `live.display_scale`
  makes the process DPI-aware and returns the DPI scale (capped to fit the screen); the
  sticker debug marks are drawn on the camera frame, which is then resized by `ui.SCALE`,
  and everything else is drawn on top at full resolution (sizes in points, `ui.P`).
  Blending uses `cv2.blendLinear` on uint8 (float NumPy blending was 33 ms at 2×); all
  drawing incl. the resize ~15 ms/frame at 2×.
- **Move path** (user idea, "like Chutes and Ladders") at the very top: every move of the
  plan as a token on a track — done ones dimmed, the current one filled in its face's color
  and enlarged (no extra ring around it: user), the ones to come outlined in their face's color; the walked part of the track
  is bright. Window of 26 tokens around the current one for long plans. The capsule sits
  under it while a plan exists.
- Top-center frosted capsule (from mockup 1): "Turn the white face" / "half turn · U2" /
  "1 of 6", icon mirrored for counter-clockwise; also scan progress (ring), "Solved", "Show
  the … face", "Lost track". It must not flicker (user): the move instruction is fixed per
  move (no "show the face" variant), and `live.SteadyCapsule` lets any other wording change
  only after it has lasted 0.5 s; a new planned move replaces it at once.
- Arrows (on the cube and on the net) in the **turning face's color** (Apple system colors),
  dark rim; one "2" in the middle of the curved arrow for half turns.
- Floating cube net bottom right (from mockup 2): no panel, soft shadow, rounded cells,
  small gap between faces (`NET_FACE_GAP` = 1.5 × cell gap).
- Sticker detections (outlines, corner dots, row/col labels) stay drawn on the cube (user
  asked to keep them). `d` cycles details: off -> stats (fps, ms, stickers, faces, placed,
  stray) -> + thresholds and keys.
- Messages are small toasts at the bottom. A confirmed planned move flashes the whole top capsule
  green (fading over 0.6 s) while it already shows the next move; nothing is drawn on the cube
  for it (user decision: the on-cube check was distracting and unreliable).

## Performance (Intel Core Ultra 7 258V, 8 cores; Arc 140V GPU via OpenCL)

- RAM is irrelevant (~220 MB used). Per-frame time is single-threaded Python overhead plus a
  few image filters; extra OpenCV threads barely help.
- `stickers.bright_mask` runs on the GPU when OpenCL is available (`USE_GPU`), identical
  output to the CPU path (checked pixel-for-pixel on 49 snapshots), ~30 ms -> ~2.5 ms.
- `faces.link_stickers` is vectorized over all sticker pairs; face growth filters candidates
  with one batched projection; side bulges are cached per sticker.
- Detection + grouping: 55 ms -> ~20 ms per frame on average (~34 ms for 3-face frames),
  identical results on all 49 snapshots. Least-squares homographies instead of RANSAC would
  save ~2 ms but change grouping on 4 snapshots (fewer stickers on a steep face), so RANSAC
  stays.

Possible later: if sticker detection is unreliable (fingers, glare, clutter), train a small
keypoint model on frames auto-labelled by the classical pipeline.

Color scheme (standard, confirmed from snapshots: yellow up + green front → orange right):
U white, D yellow, F green, B blue, R red, L orange.
