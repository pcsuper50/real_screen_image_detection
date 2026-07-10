"""
diagnose_timing.py
Breaks down timing step-by-step on a handful of your actual images, so we
can pinpoint exactly where the slowdown is coming from (image decode vs.
feature math vs. disk/antivirus overhead).

Usage:
    python diagnose_timing.py --dir real --n 5
"""

import argparse
import glob
import os
import time

import cv2
from PIL import Image

from features import (
    TARGET_SIZE, moire_score, noise_texture_score,
    lbp_texture_score, color_cast_score, glare_score,
)

VALID_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="real")
    ap.add_argument("--n", type=int, default=5)
    args = ap.parse_args()

    files = [f for f in glob.glob(os.path.join(args.dir, "*")) if f.lower().endswith(VALID_EXT)][:args.n]

    if not files:
        print("No images found in", args.dir)
        return

    for path in files:
        size_kb = os.path.getsize(path) / 1024
        print(f"\n=== {path} ({size_kb:.0f} KB) ===")

        t0 = time.perf_counter()
        with Image.open(path) as im:
            w, h = im.size
        t1 = time.perf_counter()
        print(f"  PIL header read:      {(t1-t0)*1000:7.2f} ms   (resolution: {w}x{h})")

        max_dim = max(w, h)
        if max_dim / 8 >= TARGET_SIZE:
            flag = cv2.IMREAD_REDUCED_COLOR_8
        elif max_dim / 4 >= TARGET_SIZE:
            flag = cv2.IMREAD_REDUCED_COLOR_4
        elif max_dim / 2 >= TARGET_SIZE:
            flag = cv2.IMREAD_REDUCED_COLOR_2
        else:
            flag = cv2.IMREAD_COLOR

        t0 = time.perf_counter()
        img = cv2.imread(path, flag)
        t1 = time.perf_counter()
        print(f"  cv2 reduced decode:    {(t1-t0)*1000:7.2f} ms   (decoded shape: {img.shape})")

        hh, ww = img.shape[:2]
        scale = TARGET_SIZE / max(hh, ww)
        t0 = time.perf_counter()
        if scale < 1.0:
            img = cv2.resize(img, (int(ww*scale), int(hh*scale)), interpolation=cv2.INTER_AREA)
        t1 = time.perf_counter()
        print(f"  cv2 resize:            {(t1-t0)*1000:7.2f} ms   (final shape: {img.shape})")

        t0 = time.perf_counter()
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        t1 = time.perf_counter()
        print(f"  grayscale convert:     {(t1-t0)*1000:7.2f} ms")

        t0 = time.perf_counter(); moire_score(gray); t1 = time.perf_counter()
        print(f"  moire_score:           {(t1-t0)*1000:7.2f} ms")

        t0 = time.perf_counter(); noise_texture_score(gray); t1 = time.perf_counter()
        print(f"  noise_texture_score:   {(t1-t0)*1000:7.2f} ms")

        t0 = time.perf_counter(); lbp_texture_score(gray); t1 = time.perf_counter()
        print(f"  lbp_texture_score:     {(t1-t0)*1000:7.2f} ms")

        t0 = time.perf_counter(); color_cast_score(img); t1 = time.perf_counter()
        print(f"  color_cast_score:      {(t1-t0)*1000:7.2f} ms")

        t0 = time.perf_counter(); glare_score(gray); t1 = time.perf_counter()
        print(f"  glare_score:           {(t1-t0)*1000:7.2f} ms")


if __name__ == "__main__":
    main()