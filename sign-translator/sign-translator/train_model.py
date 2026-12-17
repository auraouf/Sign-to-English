#!/usr/bin/env python3
"""Step 2 - Train a classifier on the recorded landmarks.

Both model choices expose `predict_proba`, which is what the live app uses for
its confidence percentage.

    python train_model.py                  # Random Forest (default, robust)
    python train_model.py --model mlp      # small neural net (smoother probabilities)

What it does:
  1. Loads data/landmarks.csv
  2. Stratified train/test split -> prints test accuracy, per-class report and a
     confusion matrix (also saved as models/confusion_matrix.png if matplotlib is installed)
  3. Re-fits on ALL data (more data = better live model) and saves the classifier
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sign_translator import config
from sign_translator.features import FEATURE_DIM


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=config.DATASET_PATH)
    p.add_argument("--output", type=Path, default=config.CLASSIFIER_PATH)
    p.add_argument("--model", choices=["rf", "mlp"], default="rf")
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--augment", type=int, default=2, help="noisy copies of each training sample")
    p.add_argument("--noise", type=float, default=0.02, help="std-dev of augmentation noise")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_dataset(path: Path):
    if not path.exists():
        raise SystemExit(f"No dataset at {path}. Run `python record_dataset.py` first.")
    labels, rows = [], []
    with open(path, newline="") as f:
        reader = csv.reader(f)
        next(reader, None)  # header
        for row in reader:
            if row:
                labels.append(row[0])
                rows.append(row[1:])
    X = np.asarray(rows, dtype=np.float32)
    y = np.asarray(labels)
    if X.shape[1] != FEATURE_DIM:
        raise SystemExit(f"Expected {FEATURE_DIM} features, found {X.shape[1]}. Re-record the data.")
    return X, y


def augment(X, y, copies: int, sigma: float, rng):
    """Add jittered copies of the training data to reduce over-fitting."""
    if copies <= 0:
        return X, y
    Xs, ys = [X], [y]
    for _ in range(copies):
        Xs.append(X + rng.normal(0, sigma, X.shape).astype(np.float32))
        ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def build_model(kind: str, seed: int):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed)
    return make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500,
                      early_stopping=True, random_state=seed),
    )


def print_confusion_matrix(cm: np.ndarray, labels) -> None:
    name_w = max(len(l) for l in labels)
    print("\nConfusion matrix (rows = true sign, columns = predicted sign):")
    print(" " * (name_w + 1) + "".join(f"{l[:3]:>4}" for l in labels))
    for lab, row in zip(labels, cm):
        print(f"{lab:<{name_w}} " + "".join(f"{v:>4}" if v else "   ." for v in row))


def save_confusion_png(cm, labels, path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from sklearn.metrics import ConfusionMatrixDisplay
    except ImportError:
        print("(install matplotlib to also save the confusion matrix as an image)")
        return
    size = max(6, len(labels) * 0.4)
    fig, ax = plt.subplots(figsize=(size, size))
    ConfusionMatrixDisplay(cm, display_labels=labels).plot(ax=ax, xticks_rotation=90, colorbar=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix image -> {path}")


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    X, y = load_dataset(args.data)

    counts = Counter(y)
    print(f"Loaded {len(y)} samples, {len(counts)} classes.")
    too_few = [l for l, c in counts.items() if c < 10]
    if too_few:
        print(f"WARNING: very few samples for {too_few} - record more of those.")
    if len(counts) < 2:
        raise SystemExit("Need at least 2 different labels to train.")

    # ---- evaluate on a held-out split -------------------------------------- #
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed)
    X_aug, y_aug = augment(X_tr, y_tr, args.augment, args.noise, rng)

    print(f"Training {args.model.upper()} on {len(y_aug)} samples "
          f"({len(y_tr)} real + augmented)...")
    model = build_model(args.model, args.seed)
    model.fit(X_aug, y_aug)

    pred = model.predict(X_te)
    labels = [str(c) for c in model.classes_]
    print(f"\n=== TEST ACCURACY: {accuracy_score(y_te, pred) * 100:.2f}% "
          f"({len(y_te)} held-out samples) ===\n")
    print(classification_report(y_te, pred, labels=labels, zero_division=0))
    cm = confusion_matrix(y_te, pred, labels=labels)
    print_confusion_matrix(cm, labels)
    save_confusion_png(cm, labels, config.CONFUSION_PNG_PATH)

    # ---- final fit on everything and save ---------------------------------- #
    print("\nRe-fitting on ALL data for the final model...")
    X_all, y_all = augment(X, y, args.augment, args.noise, rng)
    final = build_model(args.model, args.seed)
    final.fit(X_all, y_all)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, args.output)
    print(f"Saved model -> {args.output}\nNext: python live_translator.py")


if __name__ == "__main__":
    main()
