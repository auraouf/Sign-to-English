#!/usr/bin/env python3
"""Step 1 - Record your own labeled hand-landmark dataset from the webcam.

For each label the recorder walks you through:
    ready  ->  (press ENTER)  ->  countdown  ->  recording N samples

Samples are wrist-relative and scale-normalised (see sign_translator/features.py)
and appended to a CSV, so you can quit and resume any time.

Examples
--------
    python record_dataset.py                               # default A-Y (no J/Z) + SPACE + BACKSPACE
    python record_dataset.py --labels A B C SPACE BACKSPACE
    python record_dataset.py --labels HELLO THANKS --samples 300   # whole-word static signs

Keys:  ENTER start | n skip label | r redo current label | q quit
Tip:   while recording, slowly move/rotate/tilt your hand a little and vary the
       distance - variety in the data is what makes the model robust.
"""
from __future__ import annotations

import argparse
import csv
import time
from collections import Counter
from pathlib import Path
from typing import List

import cv2
import numpy as np

from sign_translator import config
from sign_translator.camera import open_camera
from sign_translator.features import FEATURE_DIM, landmarks_to_features
from sign_translator.hand_tracker import HandTracker
from sign_translator.hud import CYAN, GREEN, GREY, RED, YELLOW, draw_hand, panel, put_text


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--labels", nargs="+", default=config.DEFAULT_LABELS, help="labels to record")
    p.add_argument("--samples", type=int, default=150, help="samples per label")
    p.add_argument("--interval", type=float, default=0.05, help="seconds between samples")
    p.add_argument("--countdown", type=float, default=3.0, help="seconds before recording starts")
    p.add_argument("--output", type=Path, default=config.DATASET_PATH)
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--width", type=int, default=config.FRAME_WIDTH)
    p.add_argument("--height", type=int, default=config.FRAME_HEIGHT)
    return p.parse_args()


# --------------------------------------------------------------------------- #
# CSV helpers
# --------------------------------------------------------------------------- #
def count_existing(path: Path) -> Counter:
    counts: Counter = Counter()
    if path.exists():
        with open(path, newline="") as f:
            reader = csv.reader(f)
            next(reader, None)  # header
            for row in reader:
                if row:
                    counts[row[0]] += 1
    return counts


def append_rows(path: Path, label: str, rows: List[np.ndarray]) -> None:
    new_file = not path.exists()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(["label"] + [f"f{i}" for i in range(FEATURE_DIM)])
        for feats in rows:
            writer.writerow([label] + [f"{v:.6f}" for v in feats])


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def main() -> None:
    args = parse_args()
    labels = [l.upper() for l in args.labels]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    existing = count_existing(args.output)

    tracker = HandTracker()
    cap = open_camera(args.camera, args.width, args.height)
    win = "Dataset Recorder"

    i, phase = 0, "ready"            # phase: ready | countdown | recording
    buffer: List[np.ndarray] = []
    phase_start, last_capture = 0.0, 0.0

    try:
        while i < len(labels):
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break
            frame = cv2.flip(frame, 1)               # mirror view, same as the live app
            obs = tracker.process(frame)
            label = labels[i]
            now = time.monotonic()

            # ---- state machine ------------------------------------------- #
            if phase == "countdown" and now - phase_start >= args.countdown:
                phase, buffer, last_capture = "recording", [], 0.0
            elif phase == "recording" and obs is not None and now - last_capture >= args.interval:
                feats = landmarks_to_features(obs.xyz, obs.handedness)
                if feats is not None:
                    buffer.append(feats)
                    last_capture = now
                if len(buffer) >= args.samples:
                    append_rows(args.output, label, buffer)
                    existing[label] += len(buffer)
                    print(f"[saved] {label}: +{len(buffer)} (total {existing[label]})")
                    i, phase, buffer = i + 1, "ready", []
                    continue

            # ---- drawing -------------------------------------------------- #
            draw_hand(frame, obs, show_lines=True, show_numbers=False)
            h, w = frame.shape[:2]
            panel(frame, (12, 12), (min(w - 12, 620), 190))
            put_text(frame, f"Sign {i + 1}/{len(labels)}:  {label}", (28, 58), 1.2, CYAN, 3)
            put_text(frame, f"already in dataset: {existing[label]}", (28, 88), 0.55, GREY, 1)
            if label in (config.SPACE_LABEL, config.BACKSPACE_LABEL):
                put_text(frame, "control sign - pick a distinct pose you'll remember",
                         (28, 114), 0.5, YELLOW, 1)

            if phase == "ready":
                put_text(frame, "Make the sign, then press ENTER", (28, 150), 0.7, GREEN, 2)
            elif phase == "countdown":
                remaining = max(0.0, args.countdown - (now - phase_start))
                put_text(frame, f"Get ready... {remaining:.1f}", (28, 150), 0.8, YELLOW, 2)
            else:
                msg, col = ("RECORDING", RED) if obs is not None else ("NO HAND - show your hand!", YELLOW)
                put_text(frame, msg, (28, 150), 0.8, col, 2)
                frac = len(buffer) / args.samples
                cv2.rectangle(frame, (28, 164), (592, 180), (60, 60, 60), -1)
                cv2.rectangle(frame, (28, 164), (28 + int(564 * frac), 180), RED, -1)
                put_text(frame, f"{len(buffer)}/{args.samples}", (500, 150), 0.6, GREEN, 1)
            put_text(frame, "ENTER start | n skip | r redo | q quit", (16, h - 18), 0.55, GREY, 1)

            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("n") and phase == "ready":
                i += 1
            elif key == 13 and phase == "ready":     # ENTER
                phase, phase_start = "countdown", now
            elif key == ord("r") and phase != "ready":
                phase, buffer = "ready", []          # discard unsaved samples
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    print("\nDataset summary (samples per label):")
    for lab in sorted(existing):
        print(f"  {lab:<10} {existing[lab]}")
    print(f"\nSaved to {args.output}\nNext: python train_model.py")


if __name__ == "__main__":
    main()
