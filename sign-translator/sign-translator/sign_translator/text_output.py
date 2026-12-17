"""English output: sentence buffer, offline cleanup, and an optional polisher hook.

Pipeline:   committed signs -> TextBuffer (raw) -> basic_cleanup (offline, instant)
                                                -> polisher hook (optional, on demand)

The polisher is ANY callable `str -> str`. Pass `None` for pure offline mode.
Two ready-made options are included:
  * `AnthropicPolisher` - cloud LLM (needs `pip install anthropic` + API key)
  * write your own local one (e.g. a spell-checker or a local LLM) - see README
"""
from __future__ import annotations

import os
import re
import threading
from typing import Callable, Optional

from . import config

Polisher = Callable[[str], str]


# --------------------------------------------------------------------------- #
# Raw text buffer
# --------------------------------------------------------------------------- #
class TextBuffer:
    """Holds the raw text typed so far by committed signs (stored lowercase)."""

    def __init__(self) -> None:
        self.text = ""

    def apply(self, token: str) -> Optional[str]:
        """Apply a committed label. Returns a just-completed word (for TTS) or None.

        * "SPACE"       -> inserts a space, finishing the current word
        * "BACKSPACE"   -> deletes one character
        * single letter -> appended
        * longer label  -> treated as a whole word (e.g. a custom "HELLO" sign)
        """
        token = token.upper()
        if token == config.SPACE_LABEL:
            word = self.text.rstrip().split(" ")[-1] if self.text.strip() else None
            if self.text and not self.text.endswith(" "):
                self.text += " "
                return word
            return None
        if token == config.BACKSPACE_LABEL:
            self.text = self.text[:-1]
            return None
        if len(token) == 1:
            self.text += token.lower()
            return None
        # whole-word label
        if self.text and not self.text.endswith(" "):
            self.text += " "
        self.text += token.lower() + " "
        return token.lower()

    def clear(self) -> None:
        self.text = ""


# --------------------------------------------------------------------------- #
# Offline cleanup (always available, zero dependencies)
# --------------------------------------------------------------------------- #
def basic_cleanup(text: str) -> str:
    """Collapse spaces, capitalise sentence starts, and fix the pronoun 'I'."""
    trailing_space = text.endswith(" ")
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"\bi\b", "I", t)
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), t)
    return t + (" " if (trailing_space and t) else "")


# --------------------------------------------------------------------------- #
# Optional polisher hook
# --------------------------------------------------------------------------- #
class AnthropicPolisher:
    """Cloud polisher using the Anthropic API. Needs ANTHROPIC_API_KEY."""

    SYSTEM = (
        "You receive text produced by a fingerspelling recognizer. It may have "
        "missing or wrong letters, missing spaces and no punctuation. Fix the "
        "spelling, spacing, capitalization and punctuation with minimal changes. "
        "Do not add new ideas. Reply with ONLY the corrected text."
    )

    def __init__(self, model: str = "claude-haiku-5-5") -> None:
        import anthropic  # optional dependency

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self._client = anthropic.Anthropic()
        self._model = model

    def __call__(self, text: str) -> str:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=300,
            system=self.SYSTEM,
            messages=[{"role": "user", "content": text}],
        )
        return "".join(b.text for b in msg.content if b.type == "text").strip()


class PolishWorker:
    """Runs the polisher in a background thread so the video never stutters."""

    def __init__(self, polisher: Optional[Polisher]) -> None:
        self._polisher = polisher
        self._lock = threading.Lock()
        self._busy = False
        self._error = False
        self._source = ""
        self._result: Optional[str] = None

    @property
    def status(self) -> str:
        if self._polisher is None:
            return "OFF"
        if self._busy:
            return "WORKING"
        return "ERROR" if self._error else "READY (p)"

    def request(self, text: str) -> None:
        text = text.strip()
        if self._polisher is None or self._busy or not text:
            return
        self._busy = True
        threading.Thread(target=self._run, args=(text,), daemon=True).start()

    def _run(self, text: str) -> None:
        try:
            out = self._polisher(text)  # type: ignore[misc]
            with self._lock:
                self._source, self._result, self._error = text, out, False
        except Exception as exc:
            print(f"[polisher] failed: {exc}")
            self._error = True
        finally:
            self._busy = False

    def result_for(self, current_text: str) -> Optional[str]:
        """The polished text, but only if it still matches what is on screen."""
        with self._lock:
            if self._result and self._source == current_text.strip():
                return self._result
        return None
