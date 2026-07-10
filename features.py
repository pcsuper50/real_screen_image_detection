"""
features.py
Extracts 5 cheap, interpretable features that distinguish a REAL photo
from a PHOTO-OF-A-SCREEN (recapture).

All features are fast (no GPU, no deep model) and designed to run in
single-digit milliseconds on a laptop CPU or a phone.
"""

import cv2
import numpy as np
from PIL import Image
from skimage.feature import local_binary_pattern

TARGET_SIZE = 512  # resize longest side to this for speed + consistency


def _load_and_resize(path_or_array):
    if isinstance(path_or_array, str):
        with Image.open(path_or_array) as im:
            im = im.convert("RGB")
            w, h = im.size
            scale = TARGET_SIZE / max(w, h)
            if scale < 1.0:
                im = im.resize((int(w * scale), int(h * scale)), Image.BILINEAR)
            img = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
    else:
        img = path_or_array
        h, w = img.shape[:2]
        scale = TARGET_SIZE / max(h, w)
        if scale < 1.0:
            img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def moire_score(gray):
    """
    Moire / periodicity detection via FFT.
    Screens display a fine, regular pixel/subpixel grid. When re-photographed,
    this aliases with the camera's own sensor grid and produces sharp,
    off-center peaks in the frequency spectrum. Real-world textures produce
    a smooth, roughly-radial falloff with no such peaks.

    We measure how much energy sits in a "mid-frequency ring" (where moire
    artifacts typically land) relative to total energy, and how "spiky"
    (non-smooth) that ring is.
    """
    f = np.fft.fft2(gray.astype(np.float32))
    fshift = np.fft.fftshift(f)
    magnitude = np.log(np.abs(fshift) + 1e-8)

    h, w = magnitude.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_r = min(cy, cx)

    # mid-band ring: 15%-45% of max radius (empirically where moire lives)
    ring_mask = (r > 0.15 * max_r) & (r < 0.45 * max_r)
    ring_vals = magnitude[ring_mask]

    total_energy = magnitude.sum() + 1e-8
    ring_energy_ratio = ring_vals.sum() / total_energy

    # "spikiness" = how much the ring deviates from its own smooth trend
    ring_std = ring_vals.std()
    ring_mean = ring_vals.mean()
    spikiness = ring_std / (ring_mean + 1e-8)

    return float(ring_energy_ratio), float(spikiness)


def noise_texture_score(gray):
    """
    High-frequency residual noise analysis.
    A camera sensor imprints natural, fairly uniform high-frequency noise.
    A photo-of-a-photo has already been through one lens+sensor+display
    cycle, so the noise is resampled/smoothed and behaves differently
    (often lower variance, more spatially clustered).
    """
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray.astype(np.float32) - blur.astype(np.float32)
    noise_std = float(residual.std())
    # spatial clustering: variance of local noise-energy across patches
    patches = []
    ph, pw = gray.shape[0] // 8, gray.shape[1] // 8
    for i in range(8):
        for j in range(8):
            patch = residual[i * ph:(i + 1) * ph, j * pw:(j + 1) * pw]
            if patch.size > 0:
                patches.append(patch.std())
    clustering = float(np.std(patches)) if patches else 0.0
    return noise_std, clustering


def lbp_texture_score(gray):
    """
    Local Binary Pattern uniformity. Screen sub-pixel structure creates a
    more regular micro-texture than most real-world surfaces.

    We only need the texture *histogram*, not a full-resolution LBP map,
    so we compute it on a smaller downsampled copy for speed -- the
    histogram shape barely changes but this is several times faster.
    """
    small = gray if max(gray.shape) <= 256 else cv2.resize(
        gray, (256, int(256 * gray.shape[0] / gray.shape[1])), interpolation=cv2.INTER_AREA
    )
    lbp = local_binary_pattern(small, P=8, R=1, method="uniform")
    hist, _ = np.histogram(lbp.ravel(), bins=10, range=(0, 10), density=True)
    # entropy of the LBP histogram: lower entropy = more regular/uniform texture
    entropy = float(-np.sum(hist * np.log(hist + 1e-8)))
    return entropy


def color_cast_score(img_bgr):
    """
    Displays often introduce a color cast (commonly blue-ish or slightly
    desaturated/oversaturated) and can clip highlights. We measure channel
    imbalance and highlight-clipping ratio.
    """
    b, g, r = cv2.split(img_bgr.astype(np.float32))
    means = np.array([b.mean(), g.mean(), r.mean()])
    channel_imbalance = float(means.std() / (means.mean() + 1e-8))

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    clipped_ratio = float(np.mean(gray > 250) + np.mean(gray < 5))

    return channel_imbalance, clipped_ratio


def glare_score(gray):
    """
    Specular highlight / glare ratio — screens reflecting ambient light
    tend to produce localized, hard-edged bright blobs.
    """
    _, bright = cv2.threshold(gray, 235, 255, cv2.THRESH_BINARY)
    ratio = float(bright.sum() / 255) / gray.size
    return ratio


def extract_features(path_or_array):
    """
    Returns a fixed-length feature vector (list of floats) for one image.
    """
    img = _load_and_resize(path_or_array)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    ring_energy_ratio, spikiness = moire_score(gray)
    noise_std, clustering = noise_texture_score(gray)
    lbp_entropy = lbp_texture_score(gray)
    channel_imbalance, clipped_ratio = color_cast_score(img)
    glare = glare_score(gray)

    return [
        ring_energy_ratio,
        spikiness,
        noise_std,
        clustering,
        lbp_entropy,
        channel_imbalance,
        clipped_ratio,
        glare,
    ]


FEATURE_NAMES = [
    "moire_ring_energy_ratio",
    "moire_spikiness",
    "noise_std",
    "noise_clustering",
    "lbp_entropy",
    "channel_imbalance",
    "clipped_ratio",
    "glare_ratio",
]