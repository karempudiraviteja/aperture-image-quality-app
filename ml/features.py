"""
Image quality feature extraction.

Extracts a set of interpretable, hand-engineered image-quality features that
are then fed into a learned classifier. Each feature is individually
meaningful (sharpness, exposure, noise, contrast, corruption indicators) so
that the final decision can be explained in terms of concrete image
statistics rather than an opaque score.
"""

import cv2
import numpy as np
from PIL import Image


def load_image_bgr(path_or_bytes):
    """Load an image as an OpenCV BGR array. Accepts a filepath or raw bytes.
    Raises ValueError on unreadable/corrupt images."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    else:
        img = cv2.imread(str(path_or_bytes), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image — file is unreadable, unsupported, or corrupt.")
    if img.size == 0 or img.shape[0] < 8 or img.shape[1] < 8:
        raise ValueError("Image is empty or too small to analyze.")
    return img


def _resize_for_analysis(img, max_dim=1024):
    """Downscale very large images for consistent, fast feature extraction."""
    h, w = img.shape[:2]
    scale = max_dim / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


def sharpness_score(gray):
    """Variance of the Laplacian. Low values indicate blur / lack of edge energy.
    This is the standard classical blur-detection metric (Pech-Canul et al.)."""
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    return float(lap.var())


def brightness_stats(gray):
    """Mean intensity and the fraction of pixels clipped at the low/high ends
    of the histogram — clipping is a stronger exposure signal than mean alone
    because a well-exposed image can still have a low mean (e.g. night scene
    shot correctly) but genuine under/over-exposure clips detail."""
    mean_intensity = float(gray.mean())
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    total = hist.sum()
    shadow_clip = float(hist[:6].sum() / total)     # near-black pixels
    highlight_clip = float(hist[250:].sum() / total)  # near-white pixels
    return mean_intensity, shadow_clip, highlight_clip


def contrast_score(gray):
    """Standard deviation of intensity — a proxy for global contrast."""
    return float(gray.std())


def noise_score(gray):
    """Estimate sensor/compression noise using the fast wavelet-free estimator
    of Immerkaer (1996): convolve with a Laplacian-like kernel that cancels
    out smooth structure, leaving mostly noise energy behind."""
    H, W = gray.shape
    M = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, M)
    sigma = np.sum(np.abs(conv)) * np.sqrt(0.5 * np.pi) / (6 * (W - 2) * (H - 2))
    return float(sigma)


def texture_energy(gray):
    """Mean gradient magnitude — low texture energy combined with low sharpness
    supports a blur diagnosis; helps disambiguate flat-but-sharp images
    (e.g. a clear sky) from genuinely blurred ones."""
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    mag = np.sqrt(gx ** 2 + gy ** 2)
    return float(mag.mean())


def saturation_stats(img_bgr):
    """Mean and std of saturation in HSV space — very low saturation across a
    non-grayscale-looking image can indicate a washed-out / faded capture."""
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    sat = hsv[:, :, 1].astype(np.float64)
    return float(sat.mean()), float(sat.std())


def corruption_indicators(img_bgr, path_or_bytes=None):
    """Heuristics for severe degradation / corruption that aren't captured by
    the smooth statistical features above: large uniform blocks (truncated
    file streaming garbage), heavy blockiness (aggressive JPEG artifacting),
    and an unusually low unique-color count relative to image size."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape

    # Blockiness: mean absolute difference across 8x8 block boundaries vs
    # within blocks. High ratio = strong JPEG block artifacts.
    def block_boundary_energy(channel):
        diffs = []
        for x in range(8, w - 1, 8):
            diffs.append(np.abs(channel[:, x].astype(np.float64) - channel[:, x - 1].astype(np.float64)).mean())
        for y in range(8, h - 1, 8):
            diffs.append(np.abs(channel[y, :].astype(np.float64) - channel[y - 1, :].astype(np.float64)).mean())
        return float(np.mean(diffs)) if diffs else 0.0

    boundary_energy = block_boundary_energy(gray)
    overall_gradient = texture_energy(gray) + 1e-6
    blockiness_ratio = boundary_energy / overall_gradient

    # Uniform "dead" region fraction: large flat patches with near-zero local
    # variance, which is characteristic of sensor dropout / truncated data.
    small = cv2.resize(gray, (max(w // 8, 8), max(h // 8, 8)))
    local_var = cv2.Laplacian(small, cv2.CV_64F).var()
    dead_region_signal = 1.0 / (1.0 + local_var)  # -> ~1 when suspiciously flat

    unique_colors = len(np.unique(img_bgr.reshape(-1, 3), axis=0))
    unique_color_ratio = unique_colors / (h * w)

    truncated_file = False
    if path_or_bytes is not None and isinstance(path_or_bytes, (bytes, bytearray)):
        try:
            Image.open(__import__("io").BytesIO(path_or_bytes)).load()
        except Exception:
            truncated_file = True

    return {
        "blockiness_ratio": blockiness_ratio,
        "dead_region_signal": dead_region_signal,
        "unique_color_ratio": unique_color_ratio,
        "truncated_file": truncated_file,
    }


FEATURE_NAMES = [
    "sharpness", "mean_intensity", "shadow_clip", "highlight_clip",
    "contrast", "noise", "texture_energy", "sat_mean", "sat_std",
    "blockiness_ratio", "dead_region_signal", "unique_color_ratio",
]


def extract_features(path_or_bytes):
    """Main entry point: returns (feature_vector: np.ndarray, raw_stats: dict).
    raw_stats is used for the human-readable explanation layer."""
    img = load_image_bgr(path_or_bytes)
    img = _resize_for_analysis(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    sharpness = sharpness_score(gray)
    mean_intensity, shadow_clip, highlight_clip = brightness_stats(gray)
    contrast = contrast_score(gray)
    noise = noise_score(gray)
    texture = texture_energy(gray)
    sat_mean, sat_std = saturation_stats(img)
    corruption = corruption_indicators(img, path_or_bytes)

    vector = np.array([
        sharpness, mean_intensity, shadow_clip, highlight_clip,
        contrast, noise, texture, sat_mean, sat_std,
        corruption["blockiness_ratio"], corruption["dead_region_signal"],
        corruption["unique_color_ratio"],
    ], dtype=np.float64)

    raw_stats = {
        "sharpness": sharpness,
        "mean_intensity": mean_intensity,
        "shadow_clip_fraction": shadow_clip,
        "highlight_clip_fraction": highlight_clip,
        "contrast": contrast,
        "noise_sigma": noise,
        "texture_energy": texture,
        "saturation_mean": sat_mean,
        "saturation_std": sat_std,
        "width": img.shape[1],
        "height": img.shape[0],
        **corruption,
    }
    return vector, raw_stats
