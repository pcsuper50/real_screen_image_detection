"""
benchmark_latency.py
Measures the TRUE per-image latency (excluding one-time Python/library
startup cost), by loading everything once and then timing predict()
across many images in a loop -- this is what latency actually looks
like in a real deployment (phone app or server), where imports happen
once at startup, not per-image.

Usage:
    python benchmark_latency.py --real_dir real --screen_dir screen
"""

import argparse
import glob
import os
import time

from features import extract_features
import pickle

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real_dir", default="real")
    ap.add_argument("--screen_dir", default="screen")
    ap.add_argument("--model", default="model.pkl")
    args = ap.parse_args()

    with open(args.model, "rb") as f:
        clf = pickle.load(f)

    files = []
    for d in (args.real_dir, args.screen_dir):
        files += [f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith(VALID_EXT)]

    if not files:
        print("No images found.")
        return

    # warm-up run (first call can be slightly slower due to caching)
    extract_features(files[0])

    times = []
    for f in files:
        t0 = time.perf_counter()
        feats = extract_features(f)
        _ = clf.predict_proba([feats])[0][1]
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    times.sort()
    n = len(times)
    avg = sum(times) / n
    p50 = times[n // 2]
    p95 = times[min(n - 1, int(n * 0.95))]

    print(f"Benchmarked on {n} images")
    print(f"Average latency: {avg:.2f} ms/image")
    print(f"Median (p50):    {p50:.2f} ms/image")
    print(f"p95:             {p95:.2f} ms/image")
    print(f"Min / Max:       {times[0]:.2f} ms / {times[-1]:.2f} ms")
    print()
    print("Note: this excludes one-time Python/library startup cost,")
    print("which happens once per app launch, not once per image --")
    print("matching how this would run in a real phone app or server.")


if __name__ == "__main__":
    main()