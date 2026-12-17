"""Optional text-to-speech via `pyttsx3`.

If pyttsx3 (or a system speech engine) is missing, the app keeps working and
the HUD simply shows "TTS: UNAVAILABLE". Speech runs in a worker thread so the
video loop never blocks.
"""
from __future__ import annotations

import queue
import threading
from typing import Optional


class Speaker:
    def __init__(self) -> None:
        self.enabled = False
        self.available = True
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        try:
            import pyttsx3  # noqa: F401  (just checking it is installed)
        except ImportError:
            self.available = False
            return
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    @property
    def status(self) -> str:
        if not self.available:
            return "UNAVAILABLE"
        return "ON" if self.enabled else "OFF"

    def toggle(self) -> None:
        if self.available:
            self.enabled = not self.enabled

    def say(self, text: Optional[str], force: bool = False) -> None:
        """Queue text to be spoken (only if TTS is enabled, unless forced)."""
        if text and self.available and (self.enabled or force):
            self._queue.put(text)

    def close(self) -> None:
        if self.available:
            self._queue.put(None)

    def _worker(self) -> None:
        import pyttsx3

        try:
            engine = pyttsx3.init()  # created in this thread (required on some OSes)
        except Exception as exc:
            print(f"[tts] disabled: {exc}")
            self.available = False
            return
        while True:
            text = self._queue.get()
            if text is None:
                break
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                print(f"[tts] error: {exc}")
