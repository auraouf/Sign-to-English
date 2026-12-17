"""Offline unit tests (no webcam / MediaPipe needed). Run: python -m pytest tests  (or python tests/test_core.py)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from sign_translator.debouncer import *
from sign_translator.features import FEATURE_DIM, landmarks_to_features
from sign_translator.text_output import TextBuffer, basic_cleanup


def fake_hand(seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (21, 3)).astype(np.float32)
    pts[0] = 0
    return pts


def test_features_invariant_to_shift_and_scale():
    h = fake_hand()
    a = landmarks_to_features(h * 100 + np.array([300, 200, 0]) * np.array([1, 1, 0]))
    b = landmarks_to_features(h * 250 + np.array([50, 400, 0]) * np.array([1, 1, 0]))
    assert a.shape == (FEATURE_DIM,)
    assert np.allclose(a, b, atol=1e-4)


def test_left_hand_mirrored():
    h = fake_hand(1)
    m = h.copy(); m[:, 0] *= -1
    assert np.allclose(landmarks_to_features(h, "Right"), landmarks_to_features(m, "Left"), atol=1e-5)


def test_debouncer_needs_n_frames_and_confidence():
    d = SignDebouncer(0.75, 4, release_frames=2)
    assert [d.update("A", 0.6).status for _ in range(3)] == [LOW_CONFIDENCE] * 3
    out = [d.update("A", 0.9) for _ in range(4)]
    assert [o.status for o in out] == [LOCKING, LOCKING, LOCKING, COMMITTED]
    assert out[-1].committed == "A"


def test_debouncer_no_spam_and_release():
    d = SignDebouncer(0.75, 2, release_frames=2)
    committed = [d.update("A", 0.95).committed for _ in range(20)]
    assert committed.count("A") == 1                      # held sign -> one letter
    d.update(None, 0)                                      # hand leaves
    assert [d.update("A", 0.95).committed for _ in range(2)][-1] == "A"   # can repeat


def test_debouncer_flicker_resets():
    d = SignDebouncer(0.75, 3)
    for lab in ["A", "A", "B", "A", "A"]:
        assert d.update(lab, 0.9).committed is None


def test_repeat_hold():
    d = SignDebouncer(0.75, 2, repeat_hold_frames=5)
    n = sum(d.update("L", 0.9).committed == "L" for _ in range(20))
    assert n >= 3


def test_text_buffer_and_cleanup():
    b = TextBuffer()
    for t in ["H", "I", "SPACE", "I", "SPACE", "A", "M", "X", "BACKSPACE"]:
        b.apply(t)
    assert b.text == "hi i am"
    assert basic_cleanup(b.text) == "Hi I am"
    assert b.apply("SPACE") == "am"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
