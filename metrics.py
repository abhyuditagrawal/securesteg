"""
metrics.py
─────────────────────────────────────────────────────────────────────────────
Performance Evaluation Module

Computes and compares steganographic quality metrics:

  • MSE  (Mean Squared Error)
  • PSNR (Peak Signal-to-Noise Ratio)
  • SSIM (Structural Similarity Index – perceptual quality)
  • BPP  (Bits Per Pixel – embedding capacity)
  • Histogram Correlation (channel-level similarity)
  • Payload Efficiency    (used bits / max capacity)
─────────────────────────────────────────────────────────────────────────────
"""

import math
import numpy as np
import cv2


# ── Core Metrics ──────────────────────────────────────────────────────────────

def mse(original: np.ndarray, stego: np.ndarray) -> float:
    """
    Mean Squared Error between *original* and *stego*.

    MSE = (1/N) * Σ (original_i - stego_i)²

    A lower MSE indicates less distortion.
    Returns 0.0 if images are identical.
    """
    if original.shape != stego.shape:
        raise ValueError(f"Shape mismatch: {original.shape} vs {stego.shape}")
    diff = original.astype(np.float64) - stego.astype(np.float64)
    return float(np.mean(diff ** 2))


def psnr(original: np.ndarray, stego: np.ndarray) -> float:
    """
    Peak Signal-to-Noise Ratio (dB).

    PSNR = 10 * log₁₀(MAX² / MSE)   where MAX = 255 for uint8.

    Typical acceptable range: > 30 dB.
    > 40 dB is excellent (imperceptible to human eye).
    Returns infinity if images are identical.
    """
    err = mse(original, stego)
    if err == 0.0:
        return float("inf")
    return 10.0 * math.log10((255.0 ** 2) / err)


def ssim(original: np.ndarray, stego: np.ndarray) -> float:
    """
    Structural Similarity Index (SSIM) in [−1, 1].

    Implemented from scratch (no external dependency).
    Computed on the luminance channel of the YCrCb conversion.
    1.0 = perfect similarity; values above 0.95 are considered excellent.
    """
    if original.ndim == 3:
        y_orig  = cv2.cvtColor(original, cv2.COLOR_RGB2GRAY).astype(np.float64)
        y_stego = cv2.cvtColor(stego,    cv2.COLOR_RGB2GRAY).astype(np.float64)
    else:
        y_orig  = original.astype(np.float64)
        y_stego = stego.astype(np.float64)

    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2

    kernel = cv2.getGaussianKernel(11, 1.5)
    kernel = kernel @ kernel.T

    mu1    = cv2.filter2D(y_orig,  -1, kernel)
    mu2    = cv2.filter2D(y_stego, -1, kernel)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.filter2D(y_orig  ** 2, -1, kernel) - mu1_sq
    sigma2_sq = cv2.filter2D(y_stego ** 2, -1, kernel) - mu2_sq
    sigma12   = cv2.filter2D(y_orig * y_stego, -1, kernel) - mu1_mu2

    numerator   = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / (denominator + 1e-10)
    return float(np.mean(ssim_map))


# ── Capacity Metrics ──────────────────────────────────────────────────────────

def bits_per_pixel_lsb(image: np.ndarray, payload_bytes: int,
                        avg_bit_depth: float = 2.0) -> dict:
    """
    Compute capacity and usage statistics for LSB mode.

    Parameters
    ----------
    image         : np.ndarray – Cover image (H×W×3).
    payload_bytes : int        – Bytes of encrypted payload embedded.
    avg_bit_depth : float      – Average bits embedded per channel
                                 (1–3; depends on texture map).
    """
    h, w, ch = image.shape if image.ndim == 3 else (*image.shape, 1)
    total_pixels      = h * w
    total_capacity_b  = int(total_pixels * ch * avg_bit_depth // 8)
    used_bits         = (payload_bytes + 4) * 8   # +4 for length prefix
    capacity_bits     = total_pixels * ch * avg_bit_depth

    return {
        "image_dimensions"    : f"{w}×{h} px",
        "total_pixels"        : total_pixels,
        "channels"            : ch,
        "avg_bits_per_channel": round(avg_bit_depth, 2),
        "max_capacity_bits"   : int(capacity_bits),
        "max_capacity_bytes"  : total_capacity_b,
        "payload_bytes"       : payload_bytes,
        "used_bits"           : used_bits,
        "bpp"                 : round(used_bits / total_pixels, 6),
        "utilization_pct"     : round(100.0 * used_bits / capacity_bits, 2),
    }


def bits_per_pixel_dct(image: np.ndarray, payload_bytes: int) -> dict:
    """
    Compute capacity and usage statistics for DCT mode.

    In DCT mode each 8×8 block contributes up to 31 mid-frequency
    coefficients (one bit each).
    """
    from stego_dct import BLOCK_SIZE, MID_FREQ_ZZ
    h_pad = image.shape[0] + (BLOCK_SIZE - image.shape[0] % BLOCK_SIZE) % BLOCK_SIZE
    w_pad = image.shape[1] + (BLOCK_SIZE - image.shape[1] % BLOCK_SIZE) % BLOCK_SIZE
    n_blocks         = (h_pad // BLOCK_SIZE) * (w_pad // BLOCK_SIZE)
    coeff_per_block  = len(MID_FREQ_ZZ)
    capacity_bits    = n_blocks * coeff_per_block
    used_bits        = (payload_bytes + 4) * 8
    h, w             = image.shape[:2]

    return {
        "image_dimensions" : f"{w}×{h} px",
        "total_blocks"     : n_blocks,
        "coeffs_per_block" : coeff_per_block,
        "max_capacity_bits": capacity_bits,
        "max_capacity_bytes": capacity_bits // 8,
        "payload_bytes"    : payload_bytes,
        "used_bits"        : used_bits,
        "bpp"              : round(used_bits / (h * w), 6),
        "utilization_pct"  : round(100.0 * used_bits / capacity_bits, 2),
    }


# ── Histogram Correlation ─────────────────────────────────────────────────────

def histogram_correlation(original: np.ndarray, stego: np.ndarray) -> dict:
    """
    Per-channel histogram correlation coefficient (Pearson).
    1.0 = identical distribution; < 0.99 is considered suspicious.
    """
    results = {}
    names   = ["Red", "Green", "Blue"]
    for i, name in enumerate(names):
        if original.ndim < 3:
            ch_orig  = original.ravel()
            ch_stego = stego.ravel()
            name     = "Gray"
        else:
            ch_orig  = original[:, :, i].ravel()
            ch_stego = stego[:, :, i].ravel()

        h_orig  = np.bincount(ch_orig.astype(np.uint8),  minlength=256).astype(float)
        h_stego = np.bincount(ch_stego.astype(np.uint8), minlength=256).astype(float)

        corr    = float(np.corrcoef(h_orig, h_stego)[0, 1])
        results[name] = round(corr, 6)

        if original.ndim < 3:
            break

    return results


# ── Full Comparison Report ────────────────────────────────────────────────────

def evaluate(original: np.ndarray, stego: np.ndarray,
             payload_bytes: int, mode: str = "lsb") -> dict:
    """
    Compute the complete quality evaluation for a cover/stego pair.

    Parameters
    ----------
    original      : np.ndarray – Original cover image.
    stego         : np.ndarray – Stego image.
    payload_bytes : int        – Number of payload bytes embedded.
    mode          : str        – "lsb" or "dct".

    Returns
    -------
    dict – All metrics combined.
    """
    err  = mse(original, stego)
    psnr_val = psnr(original, stego)
    ssim_val = ssim(original, stego)
    hist_corr = histogram_correlation(original, stego)

    if mode.lower() == "lsb":
        cap = bits_per_pixel_lsb(original, payload_bytes)
    else:
        cap = bits_per_pixel_dct(original, payload_bytes)

    quality_label = _quality_label(psnr_val)

    return {
        "mode"               : mode.upper(),
        "mse"                : round(err, 6),
        "psnr_db"            : round(psnr_val, 4) if not math.isinf(psnr_val) else "∞ (lossless)",
        "ssim"               : round(ssim_val, 6),
        "quality_label"      : quality_label,
        "histogram_correlation": hist_corr,
        "capacity"           : cap,
    }


def compare_modes(original: np.ndarray,
                  stego_lsb: np.ndarray, stego_dct: np.ndarray,
                  payload_bytes: int) -> dict:
    """
    Return a side-by-side comparison of LSB vs DCT metrics.
    """
    lsb_metrics = evaluate(original, stego_lsb, payload_bytes, mode="lsb")
    dct_metrics = evaluate(original, stego_dct, payload_bytes, mode="dct")
    return {"lsb": lsb_metrics, "dct": dct_metrics}


def _quality_label(psnr_val: float) -> str:
    if math.isinf(psnr_val):
        return "Perfect (lossless)"
    if psnr_val >= 45:
        return "Excellent (imperceptible)"
    if psnr_val >= 35:
        return "Good (virtually invisible)"
    if psnr_val >= 25:
        return "Fair (slight degradation)"
    return "Poor (visible artefacts)"
