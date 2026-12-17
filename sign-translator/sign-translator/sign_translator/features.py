"""Turn raw hand landmarks into a position/size-independent feature vector.

The recorder, the trainer and the live app ALL call `landmarks_to_features`,
so training data and live data are guaranteed to be processed identically.

Normalisation steps
-------------------
1. Wrist-relative : subtract the wrist (landmark 0) so the hand's position in
                    the image no longer matters.
2. Scale          : divide by the wrist -> middle-finger-knuckle distance
                    (landmark 9). This "palm size" does not change when you
                    curl your fingers, but does change with camera distance,
                    so dividing by it makes the features distance-invariant.
3. Handedness     : left hands are mirrored (x -> -x) so one model works for
                    both hands. Disable by passing `mirror_left=False`
                    (you must then record and run with the same setting).
4. The wrist is now always (0, 0, 0), so it is dropped -> 20 points * 3 = 60.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

FEATURE_DIM = 60
_MIDDLE_KNUCKLE = 9


def landmarks_to_features(
    xyz: np.ndarray,
    handedness: Optional[str] = None,
    mirror_left: bool = True,
) -> Optional[np.ndarray]:
    """Return a (60,) float32 vector, or None if the hand is degenerate."""
    pts = np.asarray(xyz, dtype=np.float32).copy()
    if pts.shape != (21, 3):
        raise ValueError(f"Expected (21, 3) landmarks, got {pts.shape}")

    pts -= pts[0]                                   # 1. wrist-relative
    if mirror_left and handedness == "Left":        # 3. canonical handedness
        pts[:, 0] *= -1

    scale = float(np.linalg.norm(pts[_MIDDLE_KNUCKLE, :2]))
    if scale < 1e-6:                                # hand collapsed to a point
        return None
    pts /= scale                                    # 2. scale normalisation

    return pts[1:].reshape(-1)                      # 4. drop the constant wrist
