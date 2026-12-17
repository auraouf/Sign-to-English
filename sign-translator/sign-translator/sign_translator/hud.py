"""All on-screen drawing: hand skeleton, confidence meter, lock-in bar, text box.

Sizes are specified for a 1280-px-wide frame and scaled automatically for other
resolutions (variable `s` below).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from . import config
from .debouncer import (COMMITTED, LOCKING, LOW_CONFIDENCE, NO_HAND,
                        WAIT_RELEASE, DebounceResult)
from .hand_tracker import HAND_CONNECTIONS, HandObservation, finger_group

FONT = cv2.FONT_HERSHEY_SIMPLEX

# Colours are BGR.
GREEN, RED, YELLOW = (80, 220, 80), (70, 70, 235), (0, 210, 255)
WHITE, GREY, DARK, CYAN = (255, 255, 255), (170, 170, 170), (20, 20, 20), (255, 200, 0)
# wrist, thumb, index, middle, ring, pinky
FINGER_COLORS = [(255, 255, 255), (0, 128, 255), (0, 220, 255),
                 (80, 220, 80), (255, 160, 0), (220, 80, 220)]


# --------------------------------------------------------------------------- #
# Small drawing helpers
# --------------------------------------------------------------------------- #
def put_text(img, text, org, scale=0.6, color=WHITE, thickness=1) -> None:
    """Text with a dark outline so it stays readable on any background."""
    cv2.putText(img, text, org, FONT, scale, DARK, thickness + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def panel(img, p1: Tuple[int, int], p2: Tuple[int, int], alpha=0.6, color=DARK) -> None:
    """Semi-transparent filled rectangle."""
    h, w = img.shape[:2]
    x1, y1 = max(0, p1[0]), max(0, p1[1])
    x2, y2 = min(w, p2[0]), min(h, p2[1])
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    img[y1:y2, x1:x2] = cv2.addWeighted(roi, 1 - alpha, np.full_like(roi, color), alpha, 0)


def wrap_text(text: str, max_w: int, scale: float, thickness: int) -> List[str]:
    """Greedy character wrap that prefers breaking at spaces."""
    lines, cur = [], ""
    for ch in text:
        trial = cur + ch
        if cv2.getTextSize(trial, FONT, scale, thickness)[0][0] > max_w and cur:
            sp = cur.rfind(" ")
            if ch == " ":
                lines.append(cur)
                cur = ""
            elif sp > 0:
                lines.append(cur[:sp])
                cur = cur[sp + 1:] + ch
            else:
                lines.append(cur)
                cur = ch
        else:
            cur = trial
    lines.append(cur)
    return lines


def fit_tail(text: str, max_w: int, scale: float, thickness: int) -> str:
    """Keep the END of `text` that fits in max_w (prefixed with '...')."""
    if cv2.getTextSize(text, FONT, scale, thickness)[0][0] <= max_w:
        return text
    while len(text) > 4 and cv2.getTextSize("..." + text, FONT, scale, thickness)[0][0] > max_w:
        text = text[1:]
    return "..." + text


def confidence_color(conf: float, threshold: float):
    if conf >= threshold:
        return GREEN
    return YELLOW if conf >= 0.5 else RED


# --------------------------------------------------------------------------- #
# Hand skeleton
# --------------------------------------------------------------------------- #
def draw_hand(img, obs: Optional[HandObservation], show_lines=True, show_numbers=True) -> None:
    """Draw the 21 landmark points, bones, and (optionally) their index numbers."""
    if obs is None:
        return
    pts = [(int(x), int(y)) for x, y in obs.pixels]
    if show_lines:
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, pts[a], pts[b], (240, 240, 240), 2, cv2.LINE_AA)
    for i, p in enumerate(pts):
        cv2.circle(img, p, 6, DARK, -1, cv2.LINE_AA)  # outline
        cv2.circle(img, p, 4, FINGER_COLORS[finger_group(i)], -1, cv2.LINE_AA)
        if show_numbers:
            put_text(img, str(i), (p[0] + 7, p[1] - 7), 0.4, WHITE, 1)


# --------------------------------------------------------------------------- #
# HUD
# --------------------------------------------------------------------------- #
@dataclass
class HudState:
    """Everything the HUD needs for one frame."""
    obs: Optional[HandObservation]
    predictions: List[Tuple[str, float]]
    debounce: DebounceResult
    fps: float
    text: str                              # text to display (already formatted)
    threshold: float = config.CONFIDENCE_THRESHOLD
    required_frames: int = config.REQUIRED_FRAMES
    polished: Optional[str] = None
    polish_status: str = "OFF"
    tts_status: str = "OFF"
    format_on: bool = True
    show_numbers: bool = True
    show_lines: bool = True
    flash: Optional[str] = None            # e.g. "ADDED: A"


def _is_ambiguous(preds: List[Tuple[str, float]]) -> bool:
    if not preds:
        return False
    top = preds[0][1]
    margin = top - preds[1][1] if len(preds) > 1 else 1.0
    return top < config.AMBIGUOUS_BELOW or margin < config.AMBIGUOUS_MARGIN


def draw_hud(img, st: HudState) -> None:
    h, w = img.shape[:2]
    s = max(0.6, w / 1280)
    _top_panel(img, st, s)
    _bottom_panel(img, st, s)
    if st.flash:
        size = cv2.getTextSize(st.flash, FONT, 1.6 * s, 4)[0]
        put_text(img, st.flash, ((w - size[0]) // 2, int(80 * s)), 1.6 * s, GREEN, 4)


def _top_panel(img, st: HudState, s: float) -> None:
    x0, y0 = 12, 12
    pw, ph = int(450 * s), int(318 * s)
    pad = int(14 * s)
    panel(img, (x0, y0), (x0 + pw, y0 + ph))
    x, y = x0 + pad, y0 + int(30 * s)

    # 1) Tracking status ----------------------------------------------------
    tracked = st.obs is not None
    col = GREEN if tracked else RED
    cv2.circle(img, (x + int(8 * s), y - int(6 * s)), int(8 * s), col, -1, cv2.LINE_AA)
    label = f"HAND TRACKED ({st.obs.handedness})" if tracked else "NO HAND DETECTED"
    put_text(img, label, (x + int(26 * s), y), 0.65 * s, col, 2)
    put_text(img, f"{st.fps:.0f} FPS", (x0 + pw - int(78 * s), y), 0.5 * s, GREY, 1)

    # 2) Top prediction + percentage -----------------------------------------
    y += int(62 * s)
    if tracked and st.predictions:
        top_label, conf = st.predictions[0]
        col = confidence_color(conf, st.threshold)
        put_text(img, f"{top_label} ({conf * 100:.1f}%)", (x, y), 1.5 * s, col, 3)
    else:
        conf, col = 0.0, GREY
        put_text(img, "-- (0.0%)", (x, y), 1.5 * s, GREY, 3)

    # 3) Confidence meter with threshold marker -----------------------------
    y += int(26 * s)
    bx0, bx1, bh = x, x0 + pw - pad, int(22 * s)
    cv2.rectangle(img, (bx0, y), (bx1, y + bh), (60, 60, 60), -1)
    cv2.rectangle(img, (bx0, y), (bx0 + int((bx1 - bx0) * conf), y + bh), col, -1)
    tx = bx0 + int((bx1 - bx0) * st.threshold)
    cv2.line(img, (tx, y - 5), (tx, y + bh + 5), WHITE, 2)
    cv2.rectangle(img, (bx0, y), (bx1, y + bh), GREY, 1)
    put_text(img, f"min {st.threshold * 100:.0f}%", (tx - int(30 * s), y - int(9 * s)),
             0.42 * s, WHITE, 1)

    # 4) Runner-up guesses when the model is unsure --------------------------
    y += bh + int(34 * s)
    if tracked and _is_ambiguous(st.predictions):
        put_text(img, "UNCERTAIN - other guesses:", (x, y), 0.55 * s, YELLOW, 1)
        for rank, (lab, p) in enumerate(st.predictions[1:], start=2):
            y += int(26 * s)
            put_text(img, f"{rank}. {lab} ({p * 100:.1f}%)", (x + int(10 * s), y), 0.6 * s, WHITE, 1)
    else:
        y += int(52 * s)

    # 5) HOLD / LOCKING IN progress -----------------------------------------
    y = y0 + ph - int(44 * s)
    d = st.debounce
    if d.status == LOCKING:
        text = f"HOLD / LOCKING IN  {d.frames}/{st.required_frames}"
        bar_col, tcol, frac = YELLOW, YELLOW, d.progress
    elif d.status in (COMMITTED, WAIT_RELEASE):
        text, bar_col, tcol, frac = "LOCKED - change sign to continue", GREEN, GREEN, 1.0
    elif d.status == LOW_CONFIDENCE:
        text, bar_col, tcol, frac = f"TOO UNSURE (<{st.threshold * 100:.0f}%) - adjust sign", RED, RED, 0.0
    else:
        text, bar_col, tcol, frac = "SHOW A HAND TO START", GREY, GREY, 0.0
    put_text(img, text, (x, y), 0.6 * s, tcol, 2)
    by = y + int(10 * s)
    cv2.rectangle(img, (bx0, by), (bx1, by + int(16 * s)), (60, 60, 60), -1)
    cv2.rectangle(img, (bx0, by), (bx0 + int((bx1 - bx0) * frac), by + int(16 * s)), bar_col, -1)
    cv2.rectangle(img, (bx0, by), (bx1, by + int(16 * s)), GREY, 1)


def _bottom_panel(img, st: HudState, s: float) -> None:
    h, w = img.shape[:2]
    ph = int(232 * s)
    x0, x1, y0 = 12, w - 12, h - ph - 10
    pad = int(14 * s)
    panel(img, (x0, y0), (x1, y0 + ph))
    inner_w = x1 - x0 - 2 * pad

    put_text(img, "ENGLISH OUTPUT", (x0 + pad, y0 + int(26 * s)), 0.55 * s, CYAN, 1)

    # Wrapped text (show the last 3 lines) with a blinking cursor.
    scale, thick = 1.0 * s, 2
    lines = wrap_text(st.text, inner_w, scale, thick)[-3:]
    if int(time.time() * 2) % 2 == 0:
        lines[-1] += "_"
    for i, line in enumerate(lines):
        put_text(img, line, (x0 + pad, y0 + int((62 + 36 * i) * s)), scale, WHITE, thick)

    # Optional LLM-polished version.
    if st.polished:
        txt = fit_tail("AI: " + st.polished, inner_w, 0.6 * s, 1)
        put_text(img, txt, (x0 + pad, y0 + int(166 * s)), 0.6 * s, GREEN, 1)

    status = (f"TTS: {st.tts_status}  |  Format: {'ON' if st.format_on else 'OFF'}  |  "
              f"Polish: {st.polish_status}  |  Numbers: {'ON' if st.show_numbers else 'OFF'}  |  "
              f"Lines: {'ON' if st.show_lines else 'OFF'}")
    put_text(img, status, (x0 + pad, y0 + int(194 * s)), 0.5 * s, GREY, 1)
    help_line = ("SPACE space | BKSP delete | c clear | l numbers | k lines | s speak | "
                 "f format | p polish | ENTER say all | q quit")
    put_text(img, help_line, (x0 + pad, y0 + int(220 * s)), 0.45 * s, GREY, 1)
