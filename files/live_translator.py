#!/usr/bin/env python3
"""Step 3 - Live webcam sign -> English translator with a full HUD.

    python live_translator.py
    python live_translator.py --threshold 0.8 --frames 10
    python live_translator.py --polisher anthropic        # optional cloud text polish

Keys
----
    SPACE      add a space            BACKSPACE  delete last character
    c          clear all text         q / ESC    quit
    l          show/hide landmark numbers
    k          show/hide skeleton lines
    s          toggle speaking each finished word (text-to-speech)
    ENTER      speak the whole sentence now
    f          toggle offline English formatting (capitalisation/spacing)
    p          polish the sentence with the optional polisher (if enabled)
"""
from __future__ import annotations

import argparse
import time
from typing import Optional

import cv2

from sign_translator import config
from sign_translator.camera import open_camera
from sign_translator.classifier import SignClassifier
from sign_translator.debouncer import COMMITTED, SignDebouncer
from sign_translator.features import landmarks_to_features
from sign_translator.hand_tracker import HandTracker
from sign_translator.hud import HudState, draw_hand, draw_hud
from sign_translator.speech import Speaker
from sign_translator.text_output import (AnthropicPolisher, PolishWorker,
                                         TextBuffer, basic_cleanup)

WINDOW = "Sign Language Translator"
BACKSPACE_KEYS = (8, 127)  # Windows / macOS+Linux


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=str(config.CLASSIFIER_PATH), help="trained classifier (.joblib)")
    p.add_argument("--threshold", type=float, default=config.CONFIDENCE_THRESHOLD,
                   help="minimum confidence (0-1) to commit a sign")
    p.add_argument("--frames", type=int, default=config.REQUIRED_FRAMES,
                   help="consecutive confident frames required to commit")
    p.add_argument("--repeat-hold", type=int, default=config.REPEAT_HOLD_FRAMES,
                   help="frames of continuous holding that repeat a letter (0 = off)")
    p.add_argument("--polisher", choices=["none", "anthropic"], default="none",
                   help="optional English polisher (none = fully offline)")
    p.add_argument("--polish-model", default="claude-haiku-5-5")
    p.add_argument("--camera", type=int, default=config.CAMERA_INDEX)
    p.add_argument("--width", type=int, default=config.FRAME_WIDTH)
    p.add_argument("--height", type=int, default=config.FRAME_HEIGHT)
    return p.parse_args()


def build_polisher(name: str, model: str):
    """Return a polisher callable, or None for offline mode / on failure."""
    if name == "none":
        return None
    try:
        return AnthropicPolisher(model)
    except Exception as exc:  # missing package, no API key, ...
        print(f"[polisher] disabled: {exc}")
        return None


def main() -> None:
    args = parse_args()

    classifier = SignClassifier.load(args.model)
    tracker = HandTracker()
    cap = open_camera(args.camera, args.width, args.height)
    debouncer = SignDebouncer(args.threshold, args.frames,
                              config.RELEASE_FRAMES, args.repeat_hold)
    buffer = TextBuffer()
    speaker = Speaker()
    polish = PolishWorker(build_polisher(args.polisher, args.polish_model))

    show_numbers, show_lines, format_on = True, True, True
    flash_text: Optional[str] = None
    flash_until = 0.0
    fps, prev = 0.0, time.perf_counter()

    def display_text() -> str:
        return basic_cleanup(buffer.text) if format_on else buffer.text.upper()

    def handle_token(token: str) -> None:
        """Apply a committed sign (or manual key) to the sentence."""
        finished_word = buffer.apply(token)
        speaker.say(finished_word)        # speaks each completed word if TTS is on

    print("Live translator running. Press q in the video window to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Camera read failed.")
                break
            frame = cv2.flip(frame, 1)    # mirror view (training used the same flip)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - prev, 1e-6)
            prev = now

            # ---- 1) track the hand --------------------------------------- #
            obs = tracker.process(frame)

            # ---- 2) classify (with real probabilities) -------------------- #
            predictions = []
            if obs is not None:
                feats = landmarks_to_features(obs.xyz, obs.handedness)
                if feats is not None:
                    predictions = classifier.predict_topk(feats, config.TOP_K)

            # ---- 3) debounce: confidence AND N consistent frames ---------- #
            if predictions:
                result = debouncer.update(predictions[0][0], predictions[0][1])
            else:
                result = debouncer.update(None, 0.0)

            if result.status == COMMITTED and result.committed:
                handle_token(result.committed)
                flash_text, flash_until = f"ADDED: {result.committed}", time.time() + 0.8

            # ---- 4) draw -------------------------------------------------- #
            draw_hand(frame, obs, show_lines, show_numbers)
            draw_hud(frame, HudState(
                obs=obs,
                predictions=predictions,
                debounce=result,
                fps=fps,
                text=display_text(),
                threshold=args.threshold,
                required_frames=args.frames,
                polished=polish.result_for(buffer.text),
                polish_status=polish.status,
                tts_status=speaker.status,
                format_on=format_on,
                show_numbers=show_numbers,
                show_lines=show_lines,
                flash=flash_text if time.time() < flash_until else None,
            ))
            cv2.imshow(WINDOW, frame)

            # ---- 5) keyboard controls ------------------------------------- #
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == 32:
                handle_token(config.SPACE_LABEL)
            elif key in BACKSPACE_KEYS:
                handle_token(config.BACKSPACE_LABEL)
            elif key == ord("c"):
                buffer.clear()
            elif key == ord("l"):
                show_numbers = not show_numbers
            elif key == ord("k"):
                show_lines = not show_lines
            elif key == ord("s"):
                speaker.toggle()
            elif key == ord("f"):
                format_on = not format_on
            elif key == ord("p"):
                polish.request(buffer.text)
            elif key == 13:
                speaker.say(polish.result_for(buffer.text) or display_text(), force=True)
    finally:
        cap.release()
        tracker.close()
        speaker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
