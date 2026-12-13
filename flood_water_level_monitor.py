#!/usr/bin/env python3
"""
Flood / water-level monitor -- relative water level inside a
calibrated gauge zone from one fixed camera.

What it does (pure OpenCV/NumPy pixels, no model file):
    * Water mask -- colour segmentation tuned for blue/teal
      water and white foam against sand, concrete and bank:
      blue must beat red by >= 25, saturation >= 28 and blue
      must be at least green, then morphology (closing fills
      the foam lace pattern, opening drops specks) and the
      largest contour is hole-filled, so foam texture and
      dark water count as one water body. Measured values are
      documented at the constants below.
    * Gauge zone -- a configurable rectangle (--gauge
      x0,y0,x1,y1 in the 1280x720 working frame; the default
      suits the demo clip, see below). Its TOP edge is the
      calibrated bank / road / dry-ground line (level 100% =
      water has reached the top of the gauge) and its BOTTOM
      edge is the low-water reference (level 0%).
    * Waterline -- the highest row inside the gauge whose
      water fraction is >= 50% with the 30 rows below it
      averaging >= 60% water, so a foam streak or spray above
      the real edge cannot fake a waterline. Level % is the
      waterline's height inside the gauge; coverage % is
      water-mask pixels as a percentage of the gauge zone.
    * States, from the smoothed level (EMA, ~1.2 s time
      constant) and its rise rate over a rolling 10 s window:
          NORMAL  below the rising test
          RISING  level >= 60% AND rise rate >= +4 level
                  points per 10 s
          FLOOD   level >= 85% (waterline within the top
                  15% of the gauge, near the bank line)
      Entry needs 1.0 s of persistence and exit thresholds
      are looser (FLOOD clears below 80%, RISING clears when
      the rate falls under +1 pt/10 s or level under 55%),
      so one noisy frame or one wave splash never logs an
      alert and a state does not flicker on its boundary.
    * Live board (level %, state, waterline row, gauge
      coverage %, rise rate, peak level, alert count, a
      vertical gauge bar with the 60/85 thresholds) plus a
      timestamped event log for every state change, written
      next to the output video as <output>_events.log and
      <output>_summary.txt.

Honest limits -- read before trusting a number:
    * Level % is a RELATIVE level inside the gauge zone of
      one camera view. It is NOT surveyed depth, discharge
      or a hydrological measurement: converting pixels to
      metres needs a surveyed staff gauge / known reference
      heights in frame and a fixed, calibrated camera.
    * The mask is colour-based. Muddy brown floodwater,
      water reflecting a bright sky or buildings, wet dark
      asphalt/sand and deep shadow can fall outside the
      blue-dominant range (or into it) and shift the
      waterline. Thresholds were measured on the demo
      footage below; a different site, season or camera
      will need them checked and the gauge re-placed.
    * The camera must be FIXED. A moving/panning camera
      moves the bank line inside the gauge and the level
      reading moves with it. Boats, people or debris
      crossing the gauge occlude water and dip coverage.
    * RISING is a rate test on the smoothed level, so
      genuine wave advance/retreat on a shore (as in the
      demo) can enter RISING; that means "water is
      advancing inside the gauge", not a forecast.

Demo calibration (default gauge 60,60,1220,660): top-down
shore footage -- dry sand at the top of frame is the "bank"
line (gauge top y=60, just below the always-dry sand strip),
open water at the bottom is the low reference (y=660). For
a river/street camera, place the gauge so its top sits on
the bank/kerb line and its bottom below the normal
waterline, e.g. --gauge 900,180,1240,700 for a right-side
vertical strip against a quay wall.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (a rendered bank/steps scene --
                concrete steps and a gauge board, water
                rising in stages past the RISING and FLOOD
                lines, holding, then receding -- fed through
                the SAME mask, gauge and state logic, judged
                only from rendered pixels; it never reads
                the simulation's ground truth. Simulation is
                an internal logic check only, never a demo
                of real performance.)

Usage (Windows CMD):
    pip install -r requirements.txt
    python flood_water_level_monitor.py --source pick
    python flood_water_level_monitor.py
    python flood_water_level_monitor.py --source 0
    python flood_water_level_monitor.py --source river.mp4 --loop --out demo.mp4
    python flood_water_level_monitor.py --simulate --duration 40 --out sim.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video. Press Q to quit.

Author: Abdul Hanan
"""

import argparse
import os
import sys
import time
from collections import deque

import cv2
import numpy as np

WORK_W = 1280
WORK_H = 720
FPS = 30.0
VIDEO_W, VIDEO_H = 960, 540
STRIP_H = 180
PANEL_W = WORK_W - VIDEO_W          # 320
CANVAS_H = VIDEO_H + STRIP_H        # 720

ANALYSE_EVERY = 3                   # pixel pipeline every 3rd frame

# Default gauge zone (x0, y0, x1, y1) in the 1280x720 working
# frame: calibrated for the demo clip (top-down shore -- gauge
# top on the dry-sand bank line, bottom in open water). Place
# it on your own bank/kerb line with --gauge for other cameras.
GAUGE_DEFAULT = (60, 60, 1220, 660)

# Water colour test, measured on the demo footage (Mixkit
# 1078, top-down shore waves, sampled over 0-22 s): foam sits
# at blue-minus-red +38..+45, saturation 40-59; teal open
# water at blue-minus-red ~+39..+41, saturation 50-93; dry
# sand at blue-minus-red +4..+12, saturation 11-21; wet sand
# at blue-minus-red +4..+26, saturation 11-41. Blue >= green
# holds for foam/water in every sample. So blue-red >= 25
# with saturation >= 28 separates water+foam from sand, with
# wet-sand sheen the closest (and mostly rejected) neighbour.
WATER_BLUE_MINUS_RED = 25
WATER_SAT_MIN = 28

WATERLINE_ROW_FRAC = 0.50           # row water fraction needed
WATERLINE_BELOW_ROWS = 30           # rows below that must agree
WATERLINE_BELOW_FRAC = 0.60

LEVEL_EMA_ALPHA = 0.08              # per analysis round (10/s,
                                    # ~1.2 s time constant)
RATE_WINDOW_S = 10.0                # rolling rise-rate window
RISING_LEVEL_PCT = 60.0             # RISING needs level >= this
RISING_RATE_PTS = 4.0               # ... and >= +4 pts / 10 s
FLOOD_LEVEL_PCT = 85.0              # FLOOD at level >= this
FLOOD_CLEAR_PCT = 80.0              # hysteresis exits
RISING_CLEAR_LEVEL_PCT = 55.0
RISING_CLEAR_RATE_PTS = 1.0
SUSTAIN_S = 1.0                     # state enter/leave persistence

STATE_COLOURS = {
    "NORMAL": (60, 230, 120),       # green (BGR)
    "RISING": (0, 190, 255),        # amber
    "FLOOD": (40, 40, 255),         # red
}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pick_file():
    """Open a file-picker dialog so the user can choose a video."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            path = filedialog.askopenfilename(
                title="Choose a video file",
                filetypes=[("Video files",
                            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                           ("All files", "*.*")],
            )
        finally:
            root.destroy()
    except Exception:
        return None
    return path or None


def open_source(source):
    """Return a cv2.VideoCapture for a path, webcam index or picker."""
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen. Pass --source <video file> or a "
                  "webcam index (e.g. --source 0).")
            sys.exit(1)
        source = path
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source!r}")
        sys.exit(1)
    return cap


def parse_gauge(text):
    try:
        parts = [int(p) for p in text.split(",")]
    except ValueError:
        parts = []
    if len(parts) != 4:
        print("--gauge must be x0,y0,x1,y1 (pixels, 1280x720 frame)")
        sys.exit(1)
    x0, y0, x1, y1 = parts
    x0 = min(max(x0, 0), WORK_W - 2)
    x1 = min(max(x1, x0 + 1), WORK_W)
    y0 = min(max(y0, 0), WORK_H - 2)
    y1 = min(max(y1, y0 + 1), WORK_H)
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------------------
# Pixel pipeline -- shared by real and simulation modes. Reads
# pixels only; the simulation is judged through this same code.
# ---------------------------------------------------------------------------
def water_mask(frame):
    """Filled water mask: blue-dominant colour test + morphology,
    largest contour hole-filled so foam lace and dark water
    count as one body and spray specks are dropped."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    b, g, r = [c.astype(np.int16) for c in cv2.split(frame)]
    water = ((b - r >= WATER_BLUE_MINUS_RED)
             & (hsv[:, :, 1] >= WATER_SAT_MIN)
             & (b >= g))
    mask = water.astype(np.uint8) * 255
    # Closing bridges the foam lace pattern; opening then drops
    # isolated specks (wet-sand glints, spray).
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    mask = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(mask)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        cv2.drawContours(filled, [largest], -1, 255, -1)
    return filled


class LevelMonitor:
    """Gauge level, rise rate, NORMAL/RISING/FLOOD states, events."""

    def __init__(self, gauge=GAUGE_DEFAULT,
                 flood_level=FLOOD_LEVEL_PCT,
                 rising_level=RISING_LEVEL_PCT,
                 rising_rate=RISING_RATE_PTS):
        self.gauge = gauge
        self.flood_level = flood_level
        self.rising_level = rising_level
        self.rising_rate = rising_rate
        self.events = []            # (t, text)
        self.rounds = 0
        self.now = 0.0
        self.mask = np.zeros((WORK_H, WORK_W), dtype=np.uint8)
        self.coverage_pct = 0.0     # water % of the gauge zone
        self.waterline_row = None   # frame row, or None
        self.level_pct = 0.0        # raw level this round
        self.level_smooth = None    # EMA level (state input)
        self.rate_pts = None        # pts per RATE_WINDOW_S, or None
        self.state = "NORMAL"
        self._history = deque()     # (t, smoothed level)
        self._candidate = None      # state being sustained toward
        self._candidate_since = None
        # Run counters.
        self.alerts = 0             # entries into RISING/FLOOD
        self.rising_episodes = 0
        self.flood_episodes = 0
        self.peak_level = 0.0
        self._level_sum = 0.0
        self.level_min = None
        self._coverage_sum = 0.0
        self.coverage_min = None
        self.coverage_max = 0.0
        self.state_seconds = {"NORMAL": 0.0, "RISING": 0.0,
                              "FLOOD": 0.0}
        self._last_t = None

    def _log(self, t, text):
        self.events.append((t, text))

    def on_loop(self, t):
        """Video wrapped: the scene jumps, so the level EMA, rate
        history and state persistence reset (a wrap must not
        look like a sudden rise). Cumulative counters continue;
        an open alert state is closed out in the log."""
        if self.state != "NORMAL":
            self._log(t, f"{self.state} END -- video looped, "
                         f"state reset")
        self.state = "NORMAL"
        self.level_smooth = None
        self.rate_pts = None
        self._history.clear()
        self._candidate = None
        self._candidate_since = None
        self._log(t, "LOOP -- video wrapped, level baseline reset")

    def level_to_row(self, level_pct):
        _x0, y0, _x1, y1 = self.gauge
        return int(round(y1 - (level_pct / 100.0) * (y1 - y0)))

    def update(self, frame, t):
        self.rounds += 1
        if self._last_t is not None:
            self.state_seconds[self.state] += t - self._last_t
        self._last_t = t
        self.now = t
        x0, y0, x1, y1 = self.gauge
        self.mask = water_mask(frame)
        zone = self.mask[y0:y1, x0:x1]
        self.coverage_pct = 100.0 * np.count_nonzero(zone) / zone.size

        # Waterline: highest row that is mostly water with the
        # rows below it agreeing (sustained edge, not spray).
        row_frac = (zone > 0).mean(axis=1)
        self.waterline_row = None
        for y in range(len(row_frac)):
            below = row_frac[y:y + WATERLINE_BELOW_ROWS]
            if row_frac[y] >= WATERLINE_ROW_FRAC \
                    and below.mean() >= WATERLINE_BELOW_FRAC:
                self.waterline_row = y0 + y
                break
        if self.waterline_row is None:
            self.level_pct = 0.0
        else:
            self.level_pct = 100.0 * (y1 - self.waterline_row) \
                / (y1 - y0)

        if self.level_smooth is None:
            self.level_smooth = self.level_pct
        else:
            self.level_smooth += LEVEL_EMA_ALPHA * (
                self.level_pct - self.level_smooth)
        self._history.append((t, self.level_smooth))
        while self._history and \
                self._history[0][0] < t - RATE_WINDOW_S - 1.0:
            self._history.popleft()
        past = [lvl for tt, lvl in self._history
                if tt <= t - RATE_WINDOW_S]
        self.rate_pts = (self.level_smooth - past[-1]) if past \
            else None

        self._level_sum += self.level_smooth
        self.level_min = self.level_smooth \
            if self.level_min is None \
            else min(self.level_min, self.level_smooth)
        self.peak_level = max(self.peak_level, self.level_smooth)
        self._coverage_sum += self.coverage_pct
        self.coverage_min = self.coverage_pct \
            if self.coverage_min is None \
            else min(self.coverage_min, self.coverage_pct)
        self.coverage_max = max(self.coverage_max,
                                self.coverage_pct)
        self._update_state(t)

    def _desired_state(self):
        """Target state from smoothed level + rate, with looser
        exit thresholds (hysteresis) for the current state."""
        level = self.level_smooth
        rate = self.rate_pts
        flood_at = self.flood_level
        if self.state == "FLOOD":
            flood_at = min(flood_at, FLOOD_CLEAR_PCT)
        if level >= flood_at:
            return "FLOOD"
        if self.state == "RISING":
            if level >= RISING_CLEAR_LEVEL_PCT and rate is not None \
                    and rate >= RISING_CLEAR_RATE_PTS:
                return "RISING"
            return "NORMAL"
        if level >= self.rising_level and rate is not None \
                and rate >= self.rising_rate:
            return "RISING"
        return "NORMAL"

    def _update_state(self, t):
        desired = self._desired_state()
        if desired == self.state:
            self._candidate = None
            self._candidate_since = None
            return
        if self._candidate != desired:
            self._candidate = desired
            self._candidate_since = t
            return
        if t - self._candidate_since < SUSTAIN_S:
            return
        old = self.state
        self.state = desired
        self._candidate = None
        self._candidate_since = None
        rate = (f"{self.rate_pts:+.1f} pts/{RATE_WINDOW_S:.0f}s"
                if self.rate_pts is not None else "rate n/a")
        if desired in ("RISING", "FLOOD"):
            self.alerts += 1
            if desired == "RISING":
                self.rising_episodes += 1
            else:
                self.flood_episodes += 1
            self._log(t, f"ALERT {desired} -- level "
                         f"{self.level_smooth:.1f}% of gauge, "
                         f"{rate}, coverage "
                         f"{self.coverage_pct:.1f}%")
        else:
            self._log(t, f"{old} END -> NORMAL -- level "
                         f"{self.level_smooth:.1f}% of gauge, "
                         f"{rate}")

    def summary(self, duration_s, frames, loop_passes):
        n = max(self.rounds, 1)
        return {
            "frames": frames,
            "duration_s": round(duration_s, 1),
            "rounds": self.rounds,
            "level_mean": round(self._level_sum / n, 1),
            "level_min": round(self.level_min or 0.0, 1),
            "level_peak": round(self.peak_level, 1),
            "level_final": round(self.level_smooth or 0.0, 1),
            "coverage_mean": round(self._coverage_sum / n, 1),
            "coverage_min": round(self.coverage_min or 0.0, 1),
            "coverage_max": round(self.coverage_max, 1),
            "coverage_final": round(self.coverage_pct, 1),
            "waterline_final": self.waterline_row,
            "state_final": self.state,
            "state_seconds": {k: round(v, 1) for k, v in
                              self.state_seconds.items()},
            "alerts": self.alerts,
            "rising_episodes": self.rising_episodes,
            "flood_episodes": self.flood_episodes,
            "loop_passes": loop_passes,
            "events": self.events,
        }


# ---------------------------------------------------------------------------
# Simulation -- rendered bank/steps scene, same pixel pipeline.
# Concrete steps descend from a dry bank (top) to a channel
# (bottom) with a gauge board on the right; teal water with a
# foam edge rises in stages (normal -> rising -> flood), holds,
# then recedes. 40 s cycle. Judged only from rendered pixels:
# the water colour passes the same blue-dominant test and the
# concrete/bank colours fail it, exactly as in real footage.
# ---------------------------------------------------------------------------
class FloodSim:
    CYCLE_S = 40.0
    # Waterline row keyframes (cycle second, row): level in the
    # default gauge (60..660) goes ~23% -> ~72% -> ~93% -> ~25%.
    KEYS = ((0, 520), (6, 520), (18, 230), (26, 100),
            (31, 100), (38, 510), (40, 510))

    def __init__(self, w=WORK_W, h=WORK_H, fps=FPS):
        self.w, self.h, self.fps = w, h, fps
        self.t = 0.0
        rng = np.random.default_rng(11)
        # Pre-generated noise tiles (cycled) -- generating full-
        # frame Gaussian noise every frame is needlessly slow.
        self._noise = [rng.integers(0, 256, (h, w, 3),
                                     dtype=np.uint8)
                       for _ in range(8)]
        self._noise_i = 0

    @staticmethod
    def _smoothstep(x):
        x = min(max(x, 0.0), 1.0)
        return x * x * (3 - 2 * x)

    def _waterline(self, ct):
        for (t0, y0), (t1, y1) in zip(self.KEYS, self.KEYS[1:]):
            if t0 <= ct <= t1:
                if t1 == t0:
                    return float(y1)
                frac = self._smoothstep((ct - t0) / (t1 - t0))
                return y0 + frac * (y1 - y0)
        return float(self.KEYS[-1][1])

    def frame(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        img[:] = (150, 160, 140)                    # bank grass (BGR)
        # Dry bank strip at the top (the gauge-top reference).
        cv2.rectangle(img, (0, 0), (self.w, 70), (120, 150, 110), -1)
        # Concrete steps descending toward the channel. Grey with
        # red >= blue, so the water test rejects them.
        for i, top in enumerate(range(70, 620, 78)):
            shade = 165 - i * 9
            cv2.rectangle(img, (0, top), (self.w, top + 78),
                          (shade - 8, shade, shade + 6), -1)
            cv2.line(img, (0, top), (self.w, top), (90, 92, 95), 3)
        # Channel bed at the bottom.
        cv2.rectangle(img, (0, 620), (self.w, self.h),
                      (105, 108, 112), -1)
        # Gauge board on the right with tick marks (white board,
        # dark ticks -- neither passes the water test).
        cv2.rectangle(img, (1150, 60), (1210, 660), (235, 235, 235), -1)
        cv2.rectangle(img, (1150, 60), (1210, 660), (40, 40, 40), 3)
        for row in range(60, 661, 60):
            cv2.line(img, (1150, row), (1182, row), (40, 40, 40), 3)
        # Water body with a foam edge, gentle wave ripple on the
        # surface line so the edge is not a perfect straight cut.
        ct = self.t % self.CYCLE_S
        wl = self._waterline(ct)
        xs = np.arange(self.w)
        ripple = 4.0 * np.sin(xs / 90.0 + self.t * 2.2) \
            + 2.0 * np.sin(xs / 37.0 - self.t * 3.1)
        surface = (wl + ripple).astype(np.int32)
        pts = np.vstack([np.column_stack([xs, surface]),
                         [[self.w - 1, self.h - 1], [0, self.h - 1]]])
        # Teal water: blue-minus-red ~+115, saturation high.
        cv2.fillPoly(img, [pts.astype(np.int32)], (175, 135, 60))
        # Foam band just below the surface line: blue-minus-red
        # ~+35, saturation ~38 -- passes the same test as foam.
        foam_pts = np.vstack([
            np.column_stack([xs, surface]),
            np.column_stack([xs[::-1], surface[::-1] + 16])])
        cv2.fillPoly(img, [foam_pts.astype(np.int32)],
                     (235, 220, 200))
        tile = self._noise[self._noise_i % len(self._noise)]
        self._noise_i += 1
        img = cv2.addWeighted(img, 1.0, tile, 0.06, -7.7)
        self.t += 1.0 / self.fps
        return img


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
_CYAN = np.full((WORK_H, WORK_W, 3), (255, 210, 0), dtype=np.uint8)


def overlay(frame, mon):
    out = frame.copy()
    # Water mask tint, blended only where the mask sits.
    blended = cv2.addWeighted(frame, 0.74, _CYAN, 0.26, 0)
    cv2.copyTo(blended, mon.mask, out)
    x0, y0, x1, y1 = mon.gauge
    # Threshold lines across the gauge (FLOOD / RISING levels).
    for level, colour, label in (
            (mon.flood_level, STATE_COLOURS["FLOOD"],
             f"FLOOD {mon.flood_level:.0f}%"),
            (mon.rising_level, STATE_COLOURS["RISING"],
             f"RISING {mon.rising_level:.0f}%")):
        row = mon.level_to_row(level)
        for x in range(x0, x1, 36):     # dashed line
            cv2.line(out, (x, row), (min(x + 20, x1), row),
                     colour, 2)
        (tw, th), _ = cv2.getTextSize(label,
                                      cv2.FONT_HERSHEY_SIMPLEX,
                                      0.62, 2)
        lx, ly = x1 - tw - 16, max(row - 8, th + 12)
        cv2.rectangle(out, (lx - 6, ly - th - 8),
                      (lx + tw + 6, ly + 6), (15, 15, 15), -1)
        cv2.putText(out, label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.62, colour, 2)
    # Gauge box + bank line label.
    cv2.rectangle(out, (x0, y0), (x1, y1), (0, 230, 255), 3)
    cv2.putText(out, "GAUGE (top = bank line)", (x0 + 8, y0 + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 230, 255), 2)
    # Measured waterline.
    if mon.waterline_row is not None:
        row = mon.waterline_row
        cv2.line(out, (x0, row), (x1, row),
                 STATE_COLOURS[mon.state], 4)
        label = (f"WATERLINE level "
                 f"{(mon.level_smooth or 0):.1f}%")
        (tw, th), _ = cv2.getTextSize(label,
                                      cv2.FONT_HERSHEY_SIMPLEX,
                                      0.72, 2)
        ly = min(max(row - 12, th + 14), WORK_H - 12)
        cv2.rectangle(out, (x0 + 8, ly - th - 10),
                      (x0 + 24 + tw, ly + 8), (15, 15, 15), -1)
        cv2.putText(out, label, (x0 + 16, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.72,
                    STATE_COLOURS[mon.state], 2)
    return out


def draw_strip(mon, w=VIDEO_W, h=STRIP_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (24, 24, 24)
    colour = STATE_COLOURS[mon.state]
    level = mon.level_smooth or 0.0
    status = (f"{mon.state} -- LEVEL {level:.1f}% OF GAUGE"
              if mon.state == "NORMAL"
              else f"!! {mon.state} -- LEVEL {level:.1f}% !!")
    cv2.putText(img, status, (24, 52), cv2.FONT_HERSHEY_SIMPLEX,
                1.05, colour, 3)
    cv2.putText(img, "Relative level inside the gauge zone -- "
                     "not surveyed depth.",
                (24, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (220, 220, 220), 2)
    cv2.putText(img, "Colour mask: muddy/reflective water and a "
                     "moving camera shift the reading.",
                (24, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (165, 165, 165), 1)
    if mon.events:
        et, text = mon.events[-1]
        cv2.putText(img, f"last: {et:.1f}s {text}"[:78],
                    (24, 164), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (190, 190, 190), 1)
    return img


def draw_panel(mon, t, mode_label, w=PANEL_W, h=CANVAS_H):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:] = (18, 18, 18)
    level = mon.level_smooth or 0.0
    rate = (f"{mon.rate_pts:+.1f} pts/10s"
            if mon.rate_pts is not None else "-- (warming up)")
    lines = [
        ("WATER LEVEL", 0.72, (0, 220, 255), 2),
        (mode_label, 0.55, (200, 200, 200), 1),
        (f"t = {t:5.1f} s", 0.55, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        (f"LEVEL: {level:.1f}%", 0.85,
         STATE_COLOURS[mon.state], 2),
        (f"STATE: {mon.state}", 0.72,
         STATE_COLOURS[mon.state], 2),
        (f"waterline row: {mon.waterline_row}", 0.55,
         (235, 235, 235), 1),
        (f"gauge coverage: {mon.coverage_pct:.1f}%", 0.55,
         (235, 235, 235), 1),
        (f"rise rate: {rate}", 0.55, (235, 235, 235), 1),
        (f"peak level: {mon.peak_level:.1f}%", 0.55,
         (200, 200, 200), 1),
        (f"alerts: {mon.alerts} "
         f"(R {mon.rising_episodes} / F {mon.flood_episodes})",
         0.55, (200, 200, 200), 1),
        ("", 0.5, (0, 0, 0), 1),
        ("GAUGE", 0.55, (235, 235, 235), 2),
    ]
    y = 36
    for text, scale, colour, thick in lines:
        if text:
            cv2.putText(img, text, (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, scale, colour,
                        thick)
        y += 30
    # Vertical gauge bar with threshold ticks and level fill.
    bar_x, bar_w = 40, 70
    bar_top, bar_bot = y + 6, y + 206
    cv2.rectangle(img, (bar_x, bar_top), (bar_x + bar_w, bar_bot),
                  (70, 70, 70), 2)
    fill_top = int(bar_bot - (level / 100.0) * (bar_bot - bar_top))
    cv2.rectangle(img, (bar_x + 2, fill_top),
                  (bar_x + bar_w - 2, bar_bot - 2),
                  STATE_COLOURS[mon.state], -1)
    for lvl, colour in ((mon.flood_level, STATE_COLOURS["FLOOD"]),
                        (mon.rising_level,
                         STATE_COLOURS["RISING"])):
        row = int(bar_bot - (lvl / 100.0) * (bar_bot - bar_top))
        cv2.line(img, (bar_x - 8, row), (bar_x + bar_w + 8, row),
                 colour, 2)
        cv2.putText(img, f"{lvl:.0f}%", (bar_x + bar_w + 16, row + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1)
    cv2.putText(img, "bank", (bar_x + bar_w + 16, bar_top + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 230, 255), 1)
    cv2.putText(img, "low", (bar_x + bar_w + 16, bar_bot + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1)
    y = bar_bot + 34
    if mon.events:
        for et, text in mon.events[-3:]:
            cv2.putText(img, f"{et:5.1f}s {text}"[:36], (14, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                        (175, 175, 175), 1)
            y += 24
    return img


def draw_canvas(frame, mon, t, mode_label):
    shown = overlay(frame, mon)
    video = cv2.resize(shown, (VIDEO_W, VIDEO_H))
    canvas = np.zeros((CANVAS_H, WORK_W, 3), dtype=np.uint8)
    canvas[0:VIDEO_H, 0:VIDEO_W] = video
    canvas[VIDEO_H:CANVAS_H, 0:VIDEO_W] = draw_strip(mon)
    canvas[0:CANVAS_H, VIDEO_W:WORK_W] = draw_panel(
        mon, t, mode_label)
    return canvas


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Flood / water-level monitor -- relative "
                    "level in a calibrated gauge zone, "
                    "NORMAL / RISING / FLOOD alerts.")
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick' "
                         "(default: pick = file-picker dialog)")
    ap.add_argument("--simulate", action="store_true",
                    help="run on the rendered bank/steps scene "
                         "instead of a video file (internal "
                         "logic check; use --duration 40 for a "
                         "full rise/fall cycle)")
    ap.add_argument("--duration", "--max-seconds", type=float,
                    default=30.0, dest="duration",
                    help="stop after this many seconds of video "
                         "(default 30)")
    ap.add_argument("--loop", action="store_true",
                    help="loop the input video until --duration; "
                         "level baseline resets at each wrap")
    ap.add_argument("--no-display", action="store_true",
                    help="do not open a display window")
    ap.add_argument("--out", default="output.mp4",
                    help="output video path (default output.mp4)")
    ap.add_argument("--gauge", default=",".join(
                        str(v) for v in GAUGE_DEFAULT),
                    help="gauge zone x0,y0,x1,y1 in the 1280x720 "
                         "frame; top edge = bank line "
                         "(default %(default)s, demo calibration)")
    ap.add_argument("--flood-level", type=float,
                    default=FLOOD_LEVEL_PCT,
                    help="level %% of gauge that raises FLOOD "
                         "(default 85)")
    ap.add_argument("--rising-level", type=float,
                    default=RISING_LEVEL_PCT,
                    help="minimum level %% for RISING (default 60)")
    ap.add_argument("--rising-rate", type=float,
                    default=RISING_RATE_PTS,
                    help="rise rate in level points per 10 s that "
                         "raises RISING (default 4)")
    args = ap.parse_args()

    stem = os.path.splitext(args.out)[0]
    events_path = stem + "_events.log"
    summary_path = stem + "_summary.txt"

    sim = FloodSim() if args.simulate else None
    cap = None
    total_frames = None
    if sim is None:
        cap = open_source(args.source)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(args.duration * FPS)

    writer = cv2.VideoWriter(args.out,
                             cv2.VideoWriter_fourcc(*"mp4v"),
                             FPS, (WORK_W, CANVAS_H))
    if not writer.isOpened():
        print(f"Could not open video writer for {args.out!r}")
        sys.exit(1)

    mon = LevelMonitor(gauge=parse_gauge(args.gauge),
                       flood_level=args.flood_level,
                       rising_level=args.rising_level,
                       rising_rate=args.rising_rate)
    if not args.no_display:
        cv2.namedWindow("Flood water-level monitor",
                        cv2.WINDOW_NORMAL)

    frame_no = 0
    t = 0.0
    started = time.time()
    mode_label = "SIMULATION" if args.simulate else "REAL MODE"
    loop_passes = 0

    while frame_no < max_frames:
        if sim is not None:
            raw = sim.frame()
        else:
            ok, raw = cap.read()
            if not ok:
                if args.loop and total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loop_passes += 1
                    mon.on_loop(t)
                    continue
                break
        frame = cv2.resize(raw, (WORK_W, WORK_H))

        if frame_no % ANALYSE_EVERY == 0:
            mon.update(frame, t)

        canvas = draw_canvas(frame, mon, t, mode_label)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Flood water-level monitor", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
        frame_no += 1
        t = frame_no / FPS

    writer.release()
    if cap is not None:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    summ = mon.summary(t, frame_no, loop_passes)
    with open(events_path, "w", encoding="utf-8") as fh:
        for et, text in mon.events:
            fh.write(f"{et:7.1f}s  {text}\n")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Flood / water-level monitor\n")
        fh.write(f"mode: {mode_label}\n")
        fh.write(f"gauge zone (x0,y0,x1,y1): {mon.gauge} "
                 f"(top edge = bank line, level 100%)\n")
        fh.write(f"duration: {summ['duration_s']} s "
                 f"({summ['frames']} frames)\n")
        fh.write(f"analysis rounds: {summ['rounds']}\n")
        fh.write(f"smoothed level % of gauge: mean "
                 f"{summ['level_mean']}, min {summ['level_min']}, "
                 f"peak {summ['level_peak']}, final "
                 f"{summ['level_final']}\n")
        fh.write(f"water coverage % of gauge: mean "
                 f"{summ['coverage_mean']}, min "
                 f"{summ['coverage_min']}, max "
                 f"{summ['coverage_max']}, final "
                 f"{summ['coverage_final']}\n")
        fh.write(f"alerts: {summ['alerts']} (RISING episodes "
                 f"{summ['rising_episodes']}, FLOOD episodes "
                 f"{summ['flood_episodes']}); final state "
                 f"{summ['state_final']}, waterline row "
                 f"{summ['waterline_final']}\n")
        fh.write(f"time in state (s): {summ['state_seconds']}\n")
        fh.write("Level is relative inside the gauge zone, NOT "
                 "surveyed depth; colour mask limits apply "
                 "(muddy/reflective water, moving camera).\n")
        fh.write(f"loop passes: {summ['loop_passes']} "
                 f"(level baseline reset at each wrap)\n")
        fh.write("events:\n")
        for et, text in mon.events:
            fh.write(f"  {et:7.1f}s  {text}\n")

    wall = time.time() - started
    print(f"Done: {frame_no} frames in {t:.1f} s of video "
          f"({wall:.0f} s wall time)")
    print(f"  rounds: {summ['rounds']} | level mean "
          f"{summ['level_mean']}% (min {summ['level_min']}, peak "
          f"{summ['level_peak']}, final {summ['level_final']})")
    print(f"  gauge coverage mean {summ['coverage_mean']}% "
          f"(min {summ['coverage_min']}, max "
          f"{summ['coverage_max']}, final "
          f"{summ['coverage_final']})")
    print(f"  alerts: {summ['alerts']} (RISING "
          f"{summ['rising_episodes']}, FLOOD "
          f"{summ['flood_episodes']}) | final state "
          f"{summ['state_final']} | time in state "
          f"{summ['state_seconds']} | loops {summ['loop_passes']}")
    print(f"  video: {args.out}")
    print(f"  events: {events_path}")
    print(f"  summary: {summary_path}")


if __name__ == "__main__":
    main()
