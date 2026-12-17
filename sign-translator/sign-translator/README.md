# Sign Language → English (webcam, hand landmarks, live HUD)

Reads hand signs from your webcam with **OpenCV + MediaPipe hand landmarks**, classifies them with
a model you train on **your own** data, and builds English text on screen. The HUD shows all 21
hand points, the live confidence %, runner-up guesses when unsure, and a "locking in" progress bar.

> **Scope:** this recognises *static* hand poses (fingerspelling letters, plus any single-pose
> words you record). It is not a full sign-language translator; signs that need motion
> (ASL **J** and **Z**, most whole words) are not supported by a single-frame classifier.

## 1. Install (Python 3.9 – 3.12)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Optional extras (everything works without them):

```bash
pip install matplotlib   # saves confusion matrix as an image
pip install pyttsx3      # text-to-speech   (Linux also: sudo apt install espeak-ng)
pip install anthropic    # cloud English polisher (then: export ANTHROPIC_API_KEY=...)
```

### Required model file

MediaPipe needs the **`hand_landmarker.task`** model. It is **downloaded automatically** into
`models/` on first run. If you are offline, download it yourself and save it as
`models/hand_landmarker.task`:

```bash
curl -L -o models/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

The *sign classifier* (`models/sign_classifier.joblib`) is produced by step 3 below.

## 2. Record your dataset

```bash
python record_dataset.py                                  # A–Y (no J/Z) + SPACE + BACKSPACE
python record_dataset.py --labels A B C SPACE BACKSPACE   # just the ones you want
python record_dataset.py --labels HELLO THANKS            # custom single-pose "words"
```

Per label: make the sign → press **ENTER** → 3-second countdown → 150 samples are captured
(`--samples N` to change). Keys: `ENTER` start · `n` skip · `r` redo · `q` quit. Data is appended to
`data/landmarks.csv`, so you can stop and resume. While recording, **slowly vary** hand position,
distance and tilt. Choose clearly different poses for `SPACE` and `BACKSPACE`.

Features are **wrist-relative and scale-normalised** (see `sign_translator/features.py`), so
position in the frame and distance from the camera barely matter; left hands are mirrored so one
model serves both hands.

## 3. Train

```bash
python train_model.py              # Random Forest
python train_model.py --model mlp  # small neural net
```

Prints **test accuracy**, a per-class report and a **confusion matrix** (also saved to
`models/confusion_matrix.png`), then re-fits on all data and saves the model. Both model types
provide `predict_proba`, which powers the live confidence percentage.

## 4. Run the live translator

```bash
python live_translator.py
python live_translator.py --threshold 0.8 --frames 10 --camera 1
```

| Key | Action | Key | Action |
|---|---|---|---|
| `SPACE` | add space | `l` | show/hide landmark numbers |
| `BACKSPACE` | delete last char | `k` | show/hide skeleton lines |
| `c` | clear text | `s` | toggle speaking finished words (TTS) |
| `f` | toggle offline formatting | `ENTER` | speak the whole sentence |
| `p` | polish with optional polisher | `q` / `ESC` | quit |

**How a sign gets committed:** the top prediction must be ≥ the threshold (default 75 %) **and**
be the same for N consecutive frames (default 8). The HUD shows `HOLD / LOCKING IN n/N` meanwhile.
After a commit the sign is *locked* until you change/release it, so holding a letter never spams.
For double letters ("LL"), drop your hand briefly between them, or use `--repeat-hold 45`.
When the model is unsure (confidence < 90 % or top-2 are close), the runner-up guesses appear.

### English cleanup & the polisher hook

* **Always offline:** `basic_cleanup` fixes spacing, sentence capitalisation and the pronoun "I" (toggle `f`).
* **Optional polisher** (off by default, so the app is 100 % offline): `--polisher anthropic`, press `p`.
  It runs in a background thread, so video never stalls.
* **Bring your own (local) polisher:** any `str -> str` callable works, e.g. in `live_translator.py`:

  ```python
  def build_polisher(name, model):
      from my_local_model import fix_text      # a spell-checker, local LLM, ...
      return fix_text
  ```

## Project layout

```
record_dataset.py        # step 1: record landmarks -> data/landmarks.csv
train_model.py           # step 2: train + accuracy + confusion matrix
live_translator.py       # step 3: live app
sign_translator/
  config.py              # paths, thresholds, defaults
  hand_tracker.py        # MediaPipe HandLandmarker wrapper
  features.py            # wrist-relative + scale normalisation
  classifier.py          # predict_proba -> top-k guesses
  debouncer.py           # confidence + N-frame commit logic
  text_output.py         # text buffer, offline cleanup, polisher hook
  speech.py              # optional TTS
  hud.py                 # all drawing
tests/test_core.py       # offline unit tests (no camera needed)
```

## Tips for good accuracy

* 100–300 samples per sign, recorded across different distances/angles/lighting; ideally with a few people.
* Look at the confusion matrix: confused pairs (e.g. ASL M/N/T) need more or more distinct samples.
* Random Forest probabilities tend to be conservative (try `--threshold 0.6`); MLP is more confident (try 0.85).
* Always run with the same camera orientation; the app mirrors the image (selfie view) in both recording and live mode.
* Re-record if you change `features.py`, since old data would no longer match.

Run the unit tests with `python tests/test_core.py` (or `pytest`).
