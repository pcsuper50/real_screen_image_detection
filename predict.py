"""
predict.py
Usage:
    python predict.py some_image.jpg

Prints a single float in [0, 1]:
    0 = REAL photo
    1 = PHOTO OF A SCREEN (recapture)

Also prints latency to stderr so it doesn't interfere with piping the
score, but for the take-home you can just read it off stdout too.
"""

import sys
import time
import pickle
import os

from features import extract_features

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.pkl")


def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def predict(image_path, clf=None):
    if clf is None:
        clf = load_model()
    feats = extract_features(image_path)
    prob_screen = clf.predict_proba([feats])[0][1]
    return float(prob_screen)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python predict.py some_image.jpg", file=sys.stderr)
        sys.exit(1)

    image_path = sys.argv[1]

    clf = load_model()

    t0 = time.time()
    score = predict(image_path, clf)
    t1 = time.time()

    print(f"{score:.4f}")
    print(f"[latency: {(t1 - t0) * 1000:.2f} ms]", file=sys.stderr)