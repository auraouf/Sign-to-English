"""Thin wrapper around the trained scikit-learn model."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import joblib
import numpy as np

from . import config


class SignClassifier:
    """Loads a trained model and returns the top-k guesses with probabilities."""

    def __init__(self, model) -> None:
        self.model = model
        self.classes: List[str] = [str(c) for c in model.classes_]
        self._make_single_sample_fast()

    @classmethod
    def load(cls, path: Path = config.CLASSIFIER_PATH) -> "SignClassifier":
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"No trained model at {path}.\n"
                "Run `python record_dataset.py` then `python train_model.py` first."
            )
        return cls(joblib.load(path))

    def _make_single_sample_fast(self) -> None:
        """Random Forests trained with n_jobs=-1 are slow for one-row predictions
        (thread start-up overhead), so force single-threaded inference."""
        steps = getattr(self.model, "steps", [("model", self.model)])
        for _, estimator in steps:
            if hasattr(estimator, "n_jobs"):
                estimator.n_jobs = 1

    def predict_topk(self, features: np.ndarray, k: int = config.TOP_K) -> List[Tuple[str, float]]:
        """Return [(label, probability), ...] sorted best-first."""
        proba = self.model.predict_proba(features.reshape(1, -1))[0]
        order = np.argsort(proba)[::-1][:k]
        return [(self.classes[i], float(proba[i])) for i in order]
