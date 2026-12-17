"""Webcam helper."""
import cv2

from . import config


def open_camera(index: int = config.CAMERA_INDEX,
                width: int = config.FRAME_WIDTH,
                height: int = config.FRAME_HEIGHT) -> cv2.VideoCapture:
    """Open the webcam or raise a helpful error."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open camera {index}. Try --camera 1, close other apps "
            "using the webcam, and check OS camera permissions."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap
