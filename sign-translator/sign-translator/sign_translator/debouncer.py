"""Temporal debouncing: decide *when* a prediction becomes real text.

A sign is committed only when BOTH are true:
  * confidence >= threshold, and
  * the same label was the top guess for `required_frames` frames in a row.

After a commit the debouncer "locks" on that sign. It will not commit again
until the signer releases it (hand disappears, or a different/unsure sign is
shown for `release_frames` frames). This stops "AAAAAAAA" spam when you hold a
letter. Optionally `repeat_hold_frames` lets a long hold repeat the letter
(handy for double letters such as "LL").
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

# Status values (used by the HUD)
NO_HAND = "NO_HAND"
LOW_CONFIDENCE = "LOW_CONFIDENCE"
LOCKING = "LOCKING"          # confident and counting up
COMMITTED = "COMMITTED"      # this frame produced output
WAIT_RELEASE = "WAIT_RELEASE"  # already committed; waiting for the sign to change


@dataclass
class DebounceResult:
    status: str
    progress: float = 0.0            # 0..1 while locking in
    committed: Optional[str] = None  # label to append (only on COMMITTED)
    candidate: Optional[str] = None
    frames: int = 0                  # consecutive confident frames so far


class SignDebouncer:
    def __init__(
        self,
        threshold: float,
        required_frames: int,
        release_frames: int = 6,
        repeat_hold_frames: int = 0,
    ) -> None:
        self.threshold = threshold
        self.required_frames = max(1, required_frames)
        self.release_frames = max(1, release_frames)
        self.repeat_hold_frames = repeat_hold_frames
        self.reset()

    def reset(self) -> None:
        self._candidate: Optional[str] = None
        self._count = 0
        self._locked: Optional[str] = None
        self._release = 0
        self._held = 0

    def update(self, label: Optional[str], confidence: float) -> DebounceResult:
        """Feed one frame's top prediction (label=None when no hand is visible)."""
        n = self.required_frames

        if label is None:                       # hand lost -> full reset
            self.reset()
            return DebounceResult(NO_HAND)

        confident = confidence >= self.threshold

        # --- Already committed: wait for the signer to let go -------------- #
        if self._locked is not None:
            if confident and label == self._locked:
                self._release = 0
                self._held += 1
                if self.repeat_hold_frames and self._held >= self.repeat_hold_frames:
                    self._held = 0              # long hold -> repeat the sign
                    return DebounceResult(COMMITTED, 1.0, label, label, n)
                return DebounceResult(WAIT_RELEASE, 1.0, None, label, n)
            self._release += 1
            if self._release < self.release_frames:
                return DebounceResult(WAIT_RELEASE, 1.0, None, self._locked, n)
            # Released: re-arm and fall through to normal handling.
            self._locked, self._release, self._held = None, 0, 0
            self._candidate, self._count = None, 0

        # --- Normal path: build up consecutive confident frames ------------- #
        if not confident:
            self._candidate, self._count = None, 0
            return DebounceResult(LOW_CONFIDENCE, 0.0, None, label)

        if label == self._candidate:
            self._count += 1
        else:
            self._candidate, self._count = label, 1

        if self._count >= n:
            self._locked, self._held, self._release = label, 0, 0
            self._candidate, self._count = None, 0
            return DebounceResult(COMMITTED, 1.0, label, label, n)

        return DebounceResult(LOCKING, self._count / n, None, label, self._count)
