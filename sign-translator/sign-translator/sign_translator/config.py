"""Central configuration: paths, thresholds, and defaults shared by all scripts.

Tweak values here (or override the important ones with command-line flags).
"""
from pathlib import Path

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

DATASET_PATH = DATA_DIR / "landmarks.csv"              # recorded training data
CLASSIFIER_PATH = MODEL_DIR / "sign_classifier.joblib"  # trained classifier
CONFUSION_PNG_PATH = MODEL_DIR / "confusion_matrix.png"

# MediaPipe hand-landmark model (downloaded automatically on first run).
HAND_MODEL_PATH = MODEL_DIR / "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# --------------------------------------------------------------------------- #
# Camera
# --------------------------------------------------------------------------- #
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# --------------------------------------------------------------------------- #
# Labels
# --------------------------------------------------------------------------- #
# Special "control" labels. They are recorded/trained like any other sign, but
# the live app turns them into actions instead of letters.
SPACE_LABEL = "SPACE"
BACKSPACE_LABEL = "BACKSPACE"

# Default recording set: ASL letters that are *static* poses (J and Z need
# motion, so they are left out) plus the two control signs.
DEFAULT_LABELS = list("ABCDEFGHIKLMNOPQRSTUVWXY") + [SPACE_LABEL, BACKSPACE_LABEL]

# --------------------------------------------------------------------------- #
# Prediction / debouncing
# --------------------------------------------------------------------------- #
CONFIDENCE_THRESHOLD = 0.75   # minimum probability needed to start "locking in"
REQUIRED_FRAMES = 8           # consecutive confident frames needed to commit
RELEASE_FRAMES = 6            # frames of "something else" needed to re-arm
REPEAT_HOLD_FRAMES = 0        # >0: keep holding a sign this long to repeat it
TOP_K = 3                     # how many guesses the HUD can show

# Runner-up guesses are shown when the model looks unsure:
AMBIGUOUS_BELOW = 0.90        # ...top confidence under this, or
AMBIGUOUS_MARGIN = 0.25       # ...top-1 beats top-2 by less than this

# --------------------------------------------------------------------------- #
# Hand tracker
# --------------------------------------------------------------------------- #
MAX_HANDS = 1
MIN_DETECTION_CONFIDENCE = 0.5
MIN_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5
