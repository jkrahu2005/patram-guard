"""Pre-flight image quality scoring, lightweight recovery, and zone cropping.

Works with Pillow + NumPy alone (no OpenCV required); uses OpenCV when available
for slightly faster Laplacian computation.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from patram_guard.schemas import QualityReport

try:
    import cv2  # type: ignore

    _HAS_CV2 = True
except ImportError:
    _HAS_CV2 = False


# Tunable quality thresholds (empirical defaults for scanned invoices)
BLUR_THRESHOLD = 90.0
CONTRAST_THRESHOLD = 28.0
SKEW_THRESHOLD_DEG = 2.5


def compute_blur_score(gray: np.ndarray) -> float:
    """Laplacian variance as a focus/sharpness measure (higher = sharper)."""
    if _HAS_CV2:
        lap = cv2.Laplacian(gray, cv2.CV_64F)
        return float(lap.var())
    # Pure NumPy 3x3 discrete Laplacian kernel: [[0,1,0],[1,-4,1],[0,1,0]]
    g = gray.astype(np.float64)
    if g.shape[0] < 3 or g.shape[1] < 3:
        return 0.0
    lap = (
        g[:-2, 1:-1]
        + g[2:, 1:-1]
        + g[1:-1, :-2]
        + g[1:-1, 2:]
        - 4.0 * g[1:-1, 1:-1]
    )
    return float(np.var(lap))


def estimate_skew_angle(gray: np.ndarray, max_angle: float = 15.0, step: float = 1.0) -> float:
    """Estimate dominant document skew angle using horizontal projection variance."""
    # Downscale for speed and binarize text vs background
    pil_small = Image.fromarray(gray).convert("L")
    scale = min(1.0, 480.0 / max(pil_small.size))
    if scale < 1.0:
        new_size = (max(64, int(pil_small.width * scale)), max(64, int(pil_small.height * scale)))
        pil_small = pil_small.resize(new_size, Image.Resampling.BILINEAR)

    arr = np.asarray(pil_small, dtype=np.float32)
    # Dark text pixels become 1, light background becomes 0
    thresh = float(np.mean(arr) - 0.5 * np.std(arr))
    binary = (arr < thresh).astype(np.float32)
    if binary.sum() < 50:
        return 0.0

    best_angle = 0.0
    best_score = -1.0
    angles = np.arange(-max_angle, max_angle + step * 0.5, step)
    bin_img = Image.fromarray((binary * 255).astype(np.uint8))

    for angle in angles:
        rotated = bin_img.rotate(float(angle), resample=Image.Resampling.NEAREST, fillcolor=0)
        proj = np.asarray(rotated, dtype=np.float32).sum(axis=1)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)

    return round(best_angle, 2)


def analyze_and_prepare(
    image: Image.Image,
    *,
    auto_recover: bool = True,
) -> tuple[Image.Image, QualityReport]:
    """Assess image quality and optionally apply conservative recovery transforms."""
    rgb = image.convert("RGB")
    gray = np.asarray(rgb.convert("L"), dtype=np.uint8)

    blur_score = compute_blur_score(gray)
    contrast_std = float(np.std(gray.astype(np.float64)))
    skew_angle = estimate_skew_angle(gray)

    is_blurry = blur_score < BLUR_THRESHOLD
    is_low_contrast = contrast_std < CONTRAST_THRESHOLD
    is_skewed = abs(skew_angle) >= SKEW_THRESHOLD_DEG
    degraded = is_blurry or is_low_contrast or is_skewed

    working = rgb
    applied: list[str] = []

    if auto_recover and degraded:
        if is_skewed:
            # Rotate opposite to detected skew; fill background white
            working = working.rotate(
                skew_angle,
                resample=Image.Resampling.BICUBIC,
                expand=True,
                fillcolor=(255, 255, 255),
            )
            applied.append(f"deskew({skew_angle:+.1f}deg)")
        if is_low_contrast:
            working = ImageOps.autocontrast(working, cutoff=1)
            working = ImageEnhance.Contrast(working).enhance(1.35)
            applied.append("autocontrast")
        if is_blurry:
            working = working.filter(ImageFilter.UnsharpMask(radius=1.6, percent=140, threshold=2))
            applied.append("unsharp_mask")

    report = QualityReport(
        width=rgb.width,
        height=rgb.height,
        blur_score=round(blur_score, 2),
        contrast_std=round(contrast_std, 2),
        skew_angle_deg=skew_angle,
        is_blurry=is_blurry,
        is_low_contrast=is_low_contrast,
        is_skewed=is_skewed,
        degraded=degraded,
        applied_enhancements=applied,
    )
    return working, report


def crop_header_band(image: Image.Image, fraction: float = 0.36) -> Image.Image:
    """Crop the top region containing vendor info, GSTIN, invoice ID, and date."""
    h = max(1, int(image.height * fraction))
    return image.crop((0, 0, image.width, h))


def crop_totals_band(image: Image.Image, start_fraction: float = 0.52, end_fraction: float = 0.94) -> Image.Image:
    """Crop the lower totals region containing subtotal, tax, discount, and grand total."""
    top = max(0, int(image.height * start_fraction))
    bottom = min(image.height, max(top + 1, int(image.height * end_fraction)))
    return image.crop((0, top, image.width, bottom))
