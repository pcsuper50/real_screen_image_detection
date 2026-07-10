"""
train.py
Trains a small classifier on top of the hand-crafted features.

Usage:
    python train.py --real_dir real --screen_dir screen --out model.pkl

Expects:
    real/   folder of ~50 real-world photos
    screen/ folder of ~50 photos-of-a-screen/printout

Prints cross-validated accuracy so you get an HONEST number (not just
training accuracy) before you write your report.
"""

import argparse
import glob
import os
import pickle
import time

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from features import extract_features, FEATURE_NAMES

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def load_folder(folder, label):
    X, y, paths = [], [], []
    files = [f for f in glob.glob(os.path.join(folder, "*")) if f.lower().endswith(VALID_EXT)]
    for f in files:
        try:
            feats = extract_features(f)
            X.append(feats)
            y.append(label)
            paths.append(f)
        except Exception as e:
            print(f"  [skip] {f}: {e}")
    return X, y, paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir", default="real")
    ap.add_argument("--screen_dir", default="screen")
    ap.add_argument("--out", default="model.pkl")
    ap.add_argument("--model", choices=["logreg", "rf"], default="logreg")
    args = ap.parse_args()

    print(f"Loading real/ (label=0) from {args.real_dir} ...")
    X_real, y_real, _ = load_folder(args.real_dir, 0)
    print(f"  {len(X_real)} real images loaded")

    print(f"Loading screen/ (label=1) from {args.screen_dir} ...")
    X_screen, y_screen, _ = load_folder(args.screen_dir, 1)
    print(f"  {len(X_screen)} screen images loaded")

    X = np.array(X_real + X_screen)
    y = np.array(y_real + y_screen)

    if len(X) < 20:
        print("WARNING: very few images loaded — check your folder paths.")

    if args.model == "logreg":
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ])
    else:
        clf = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=4, class_weight="balanced", random_state=42)),
        ])

    # 5-fold cross-validation for an HONEST accuracy estimate
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
    print(f"\nCross-validated accuracy: {scores.mean()*100:.1f}% (+/- {scores.std()*100:.1f}%)")
    print(f"Fold scores: {[f'{s*100:.1f}%' for s in scores]}")

    # fit on all data for the final shipped model
    clf.fit(X, y)

    # feature importance / coefficients for your report
    if args.model == "logreg":
        coefs = clf.named_steps["clf"].coef_[0]
        print("\nFeature weights (positive = pushes toward SCREEN):")
        for name, c in sorted(zip(FEATURE_NAMES, coefs), key=lambda t: -abs(t[1])):
            print(f"  {name:28s} {c:+.3f}")
    else:
        imps = clf.named_steps["clf"].feature_importances_
        print("\nFeature importances:")
        for name, imp in sorted(zip(FEATURE_NAMES, imps), key=lambda t: -t[1]):
            print(f"  {name:28s} {imp:.3f}")

    # latency benchmark
    sample = (X_real + X_screen)
    if sample:
        n_trials = 20
        t0 = time.time()
        for _ in range(n_trials):
            clf.predict_proba([X[0]])
        t1 = time.time()
        print(f"\nClassifier inference latency: {(t1-t0)/n_trials*1000:.3f} ms/image (feature extraction not included, timed separately in predict.py)")

    with open(args.out, "wb") as f:
        pickle.dump(clf, f)
    print(f"\nSaved model to {args.out}")


if __name__ == "__main__":
    main()