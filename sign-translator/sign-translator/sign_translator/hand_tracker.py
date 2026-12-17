"""Hand landmark tracking (MediaPipe Tasks `HandLandmarker`).

This module hides all MediaPipe details behind two small pieces:

* `HandTracker.process(frame_bgr)` -> `HandObservation | None`
* `HAND_CONNECTIONS`               -> bone list used to draw the skeleton

MediaPipe is imported lazily so that the trainer and unit tests can run on
machines where it is not installed.
"""
from __future__ import annotations

import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from . import config

# The 21 landmarks: 0 = wrist, then 4 joints per finger (thumb, index, middle,
# ring, pinky), each ordered from the knuckle to the fingertip.
NUM_LANDMARKS = 21

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),            # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),            # index
    (5, 9), (9, 10), (10, 11), (11, 12),       # middle
    (9, 13), (13, 14), (14, 15), (15, 16),     # ring
    (13, 17), (17, 18), (18, 19), (19, 20),    # pinky
    (0, 17),                                   # palm edge
]


def finger_group(index: int) -> int:
    """0 = wrist, 1 = thumb, 2 = index, 3 = middle, 4 = ring, 5 = pinky."""
    return 0 if index == 0 else 1 + (index - 1) // 4


@dataclass
class HandObservation:
    """One tracked hand in a single frame."""

    # (21, 3) array: x and y in *pixels*, z in pixel-like units (relative depth
    # to the wrist). Using pixels keeps the aspect ratio correct when we later
    # normalise the hand's scale.
    xyz: np.ndarray
    handedness: str          # "Left" or "Right" (from the user's point of view)
    handedness_score: float

    @property
    def pixels(self) -> np.ndarray:
        """(21, 2) integer pixel coordinates for drawing."""
        return self.xyz[:, :2].astype(np.int32)


def ensure_model(path: Path = config.HAND_MODEL_PATH) -> Path:
    """Download the MediaPipe hand-landmarker model if it is not present."""
    path = Path(path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[setup] Downloading hand landmark model to {path} ...")
    tmp = path.with_suffix(".part")
    try:
        urllib.request.urlretrieve(config.HAND_MODEL_URL, tmp)
        tmp.rename(path)
    except Exception as exc:  # network down, proxy, etc.
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"Could not download the hand model ({exc}).\n"
            f"Download it manually and save it as:\n  {path}\n"
            f"URL: {config.HAND_MODEL_URL}"
        ) from exc
    print("[setup] Model downloaded.")
    return path


class HandTracker:
    """Detects and tracks hand landmarks in a stream of BGR frames."""

    def __init__(
        self,
        model_path: Path = config.HAND_MODEL_PATH,
        max_hands: int = config.MAX_HANDS,
        min_detection: float = config.MIN_DETECTION_CONFIDENCE,
        min_presence: float = config.MIN_PRESENCE_CONFIDENCE,
        min_tracking: float = config.MIN_TRACKING_CONFIDENCE,
    ) -> None:
        import mediapipe as mp  # lazy import (see module docstring)
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        self._mp = mp
        model_path = ensure_model(model_path)
        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,  # enables frame-to-frame tracking
            num_hands=max_hands,
            min_hand_detection_confidence=min_detection,
            min_hand_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr: np.ndarray) -> Optional[HandObservation]:
        """Return the first detected hand, or None if no hand is visible."""
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs strictly increasing timestamps in milliseconds.
        ts = int((time.monotonic() - self._t0) * 1000)
        ts = max(ts, self._last_ts + 1)
        self._last_ts = ts

        result = self._landmarker.detect_for_video(mp_image, ts)
        if not result.hand_landmarks:
            return None

        landmarks = result.hand_landmarks[0]
        xyz = np.array([[p.x * w, p.y * h, p.z * w] for p in landmarks], dtype=np.float32)
        side = result.handedness[0][0]
        return HandObservation(xyz, side.category_name, float(side.score))

    def close(self) -> None:
        self._landmarker.close()
