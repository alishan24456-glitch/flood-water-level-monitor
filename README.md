# Flood Water-Level Monitor — relative level in a calibrated gauge zone, NORMAL / RISING / FLOOD alerts

One fixed camera in, a live water-level board out. Pure
OpenCV/NumPy pixels — no model file, nothing to download:

- **Water mask** — colour segmentation tuned for blue/teal
  water and white foam against sand, concrete and bank:
  blue must beat red by ≥ 25, saturation ≥ 28 and blue at
  least green, then morphology (closing fills the foam lace
  pattern, opening drops specks) and the largest contour is
  hole-filled, so foam texture and dark water count as one
  water body. Thresholds were measured on the demo footage
  (foam blue−red +38…+45, saturation 40–59; teal water
  blue−red ~+39…+41, saturation 50–93; dry sand blue−red
  +4…+12, saturation 11–21; wet sand blue−red +4…+26).
- **Gauge zone** — a configurable rectangle (`--gauge
  x0,y0,x1,y1` in the 1280×720 working frame). Its **top edge
  is the calibrated bank / kerb / dry-ground line** (level
  100% = water reached the top of the gauge) and its bottom
  edge is the low-water reference (level 0%). The default
  `60,60,1220,660` is calibrated for the demo clip; for a
  river/street camera place the top on the bank line and the
  bottom below the normal waterline (e.g. a right-side strip
  `--gauge 900,180,1240,700` against a quay wall).
- **Waterline** — the highest row inside the gauge whose
  water fraction is ≥ 50% with the 30 rows below averaging
  ≥ 60% water, so foam streaks/spray above the real edge
  cannot fake a waterline. **Level %** is the waterline's
  height inside the gauge; **coverage %** is water-mask
  pixels as a percentage of the gauge zone.
- **States** from the smoothed level (EMA, ~1.2 s time
  constant) and its rise rate over a rolling 10 s window:
  **NORMAL**, **RISING** (level ≥ 60% *and* rise rate
  ≥ +4 level points per 10 s), **FLOOD** (level ≥ 85% —
  waterline within the top 15% of the gauge, near the bank
  line). Entry needs 1.0 s of persistence and exit thresholds
  are looser (FLOOD clears below 80%, RISING clears when the
  rate falls under +1 pt/10 s or level under 55%), so a
  single splash never logs an alert and states do not flicker.
- **Live board** — level %, state, waterline row, gauge
  coverage %, rise rate, peak level, alert count and a
  vertical gauge bar with the 60/85 thresholds — plus a
  timestamped event log for every state change, written next
  to the output video as `<output>_events.log` /
  `<output>_summary.txt`.

## Honest framing

- **Level % is a relative level inside the gauge zone of one
  camera view. It is NOT surveyed depth, discharge or a
  hydrological measurement.** Converting pixels to metres
  needs surveyed reference heights in frame and a fixed,
  calibrated camera.
- **The mask is colour-based.** Muddy brown floodwater, water
  reflecting a bright sky or buildings, wet dark asphalt/sand
  and deep shadow can fall outside the blue-dominant range
  (or into it) and shift the waterline. Thresholds were
  measured on the demo footage below; a different site,
  season or camera will need them checked and the gauge
  re-placed.
- **The camera must be fixed.** A moving/panning camera moves
  the bank line inside the gauge and the reading moves with
  it. Boats, people or debris crossing the gauge occlude
  water and dip coverage.
- **RISING is a rate test on the smoothed level**, so genuine
  wave advance/retreat on a shore (as in the demo) can enter
  RISING; that means "water is advancing inside the gauge",
  not a forecast.

## Demo (real footage)

`flood-water-level-monitor-demo.mp4` — real free-licence stock
footage, **"Waves crash on the shore"** (Mixkit video 1078,
Mixkit Licence, downloaded fresh for this project, never used
by any earlier one). Top-down shore: dry sand at the top of
frame is the gauge's bank line, waves advance and retreat
over the wet sand below it. The working copy is the first
21.0 s of the 45.7 s original (1280×720, converted to
30 fps) looped to 30 s (loop at 21.0 s, logged; level
baseline reset) — the later part of the original drifts
seaward until the sand leaves frame, so it is not used. The
camera is a near-fixed aerial hover over the used segment
with slight drift. H.264 copy in
`../project-demos/linkedin-h264/` (codec-verified h264,
yuv420p, faststart).

Measured on the demo (see
`flood-water-level-monitor-demo_summary.txt` for exact
counters): 900 frames, 300 analysis rounds, **smoothed level
mean 71.7% of gauge** (min 58.5, peak 82.0, final 62.8),
**gauge water coverage mean 75.1%** (min 62.2, max 85.5,
final 71.3), **1 alert: one RISING episode** (15.6 s, level
78.4%, +13.3 pts/10 s, coverage 85.4% — a wave set advancing
up the sand after a retreat; cleared 20.6 s), **0 FLOOD**
(peak 82.0% stayed below the 85% flood line, so no flood
alert was forced on calm footage). Time in state: NORMAL
24.9 s / RISING 5.0 s / FLOOD 0.0 s. Frames inspected at
5 s, 17 s and 27 s: cyan mask follows foam+teal water and
stops at the wet-sand edge without swallowing dry sand,
waterline sits on the sustained foam edge, gauge/threshold
lines and board read correctly, no label overflow. This
demonstrates waterline/level tracking and a genuine
advance-rate alert on shore footage — it is not a river
flood event, and the FLOOD state is verified in simulation
only (below).

## Simulation (internal logic check only — NOT the demo)

`--simulate` renders a bank/steps scene — concrete steps
descending from a dry bank to a channel, a gauge board on
the right, teal water with a foam edge rising in stages,
holding, then receding (40 s cycle). The same mask, gauge
and state logic judges it from rendered pixels only; it
never reads the simulation's ground truth. Verified
13 Dec 2026 (`--duration 40`): 1200 frames, 400 rounds,
level mean 57.5% (min 23.3, peak 93.4, final 26.6), gauge
coverage mean 57.6% (min 23.4, max 93.4), **exactly 2
alerts** — RISING at 16.5 s (level 65.1%, +41.7 pts/10 s),
FLOOD at 24.8 s (level 88.6%, +31.5 pts/10 s), clearing to
NORMAL at 34.9 s as the water recedes (level 68.0%,
−20.9 pts/10 s). Time in state: NORMAL 21.5 s / RISING
8.3 s / FLOOD 10.1 s. The full NORMAL → RISING → FLOOD →
NORMAL sequence is therefore verified in simulation; on
real footage only NORMAL and RISING occurred.

## Run it (Windows CMD)

```cmd
pip install -r requirements.txt
python flood_water_level_monitor.py
python flood_water_level_monitor.py --source pick
python flood_water_level_monitor.py --source 0
python flood_water_level_monitor.py --source river.mp4 --loop --out demo.mp4
python flood_water_level_monitor.py --source river.mp4 --gauge 900,180,1240,700 --out demo.mp4
python flood_water_level_monitor.py --simulate --duration 40 --out sim.mp4
```

Press **Q** to quit. Options: `--duration` (default 30 s),
`--loop`, `--no-display`, `--out` (default `output.mp4`),
`--gauge` (default `60,60,1220,660`), `--flood-level`
(default 85), `--rising-level` (default 60), `--rising-rate`
(default 4 pts/10 s).

## Stack

Python, OpenCV (colour segmentation + morphology), NumPy.

Author: Abdul Hanan
