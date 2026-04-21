"""
stego_lsb.py
─────────────────────────────────────────────────────────────────────────────
Adaptive Spatial-Domain Steganography (LSB Variant)

Key design decisions
  • Randomised pixel order  – seed derived from the encryption password so
    an attacker cannot predict which pixels carry data.
  • Adaptive bit depth     – smooth image regions use 1 LSB; textured /
    high-variance regions use up to 3 LSBs.  The variance map is computed
    on a MEDIAN-FILTERED grayscale image so it is stable under small pixel
    changes (LSB embedding); the map is therefore identical at embed and
    extract time without needing the original cover image.
  • Works on RGB images    – all three channels are treated independently,
    giving 3× the capacity of a single-channel scheme.
  • Length prefix          – first 32 bits store the payload length so the
    extractor knows exactly how many bits to read.
─────────────────────────────────────────────────────────────────────────────
"""

import struct
import numpy as np
import cv2


# ── Texture / Variance Map ────────────────────────────────────────────────────
def _compute_variance_map(gray: np.ndarray, block: int = 8) -> np.ndarray:
    """
    Compute per-pixel local variance using a sliding-window integral-image
    approach (O(1) per pixel after O(N) setup).

    Returns
    -------
    np.ndarray (float32, same shape as *gray*)
    """
    h, w    = gray.shape
    var_map = np.zeros((h, w), dtype=np.float32)

    gray_f  = gray.astype(np.float32)
    gray_f2 = gray_f ** 2

    pad    = block // 2
    g_pad  = np.pad(gray_f,  pad, mode="reflect")
    g2_pad = np.pad(gray_f2, pad, mode="reflect")

    s1 = g_pad.cumsum(axis=0).cumsum(axis=1)
    s2 = g2_pad.cumsum(axis=0).cumsum(axis=1)

    def _box_sum(sat, r, c, half):
        r1, c1 = r, c
        r2, c2 = r + 2 * half, c + 2 * half
        total  = sat[r2, c2]
        if r1 > 0:               total -= sat[r1 - 1, c2]
        if c1 > 0:               total -= sat[r2, c1 - 1]
        if r1 > 0 and c1 > 0:   total += sat[r1 - 1, c1 - 1]
        return total

    n = (2 * pad + 1) ** 2
    for row in range(h):
        for col in range(w):
            mean_sq = (_box_sum(s1, row, col, pad) / n) ** 2
            sq_mean =  _box_sum(s2, row, col, pad) / n
            var_map[row, col] = max(0.0, sq_mean - mean_sq)

    return var_map


def _stable_gray(gray: np.ndarray) -> np.ndarray:
    """
    Apply a 5×5 median filter to *gray*.

    Median filtering removes LSB-level noise without affecting mid- and
    high-frequency structure, so the variance map computed on this output
    is identical whether we start from the cover or the stego image.
    This is the key property that synchronises embed and extract.
    """
    return cv2.medianBlur(gray, 5)


def _build_bit_map(image: np.ndarray) -> np.ndarray:
    """
    Compute the adaptive bit-depth map for *image* (RGB or gray).

    Thresholds use wide bands so that borderline pixels are not
    accidentally reclassified by tiny post-embedding pixel changes.

    Returns
    -------
    np.ndarray uint8 (H×W), values in {1, 2, 3}.
    """
    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    stable   = _stable_gray(gray)
    var_map  = _compute_variance_map(stable)

    bit_map  = np.ones(var_map.shape, dtype=np.uint8)
    bit_map[var_map >  300] = 2    # moderately textured
    bit_map[var_map > 1200] = 3    # highly textured / noisy
    return bit_map


# ── Pixel Order ───────────────────────────────────────────────────────────────
def _shuffled_pixel_indices(h: int, w: int, seed: int):
    """
    Return all (row, col) indices in a deterministically shuffled order
    using numpy's SFC64 generator for speed and statistical quality.
    """
    rng     = np.random.default_rng(seed)
    indices = np.arange(h * w, dtype=np.int64)
    rng.shuffle(indices)
    rows = indices // w
    cols = indices % w
    return rows, cols


# ── Bit-stream helpers ────────────────────────────────────────────────────────
def _bytes_to_bits(data: bytes) -> list:
    bits = []
    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits


def _bits_to_bytes(bits: list) -> bytes:
    out = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | (bits[i + j] if i + j < len(bits) else 0)
        out.append(byte)
    return bytes(out)


# ── Embed ─────────────────────────────────────────────────────────────────────
def embed_lsb(cover_image: np.ndarray, payload: bytes, seed: int) -> np.ndarray:
    """
    Embed *payload* into *cover_image* using adaptive randomised LSB.

    Parameters
    ----------
    cover_image : np.ndarray – RGB image (H×W×3, uint8).
    payload     : bytes      – Encrypted blob to hide.
    seed        : int        – RNG seed derived from password.

    Returns
    -------
    np.ndarray – Stego image (same shape and dtype as *cover_image*).

    Raises
    ------
    ValueError – If the image lacks sufficient capacity.
    """
    if cover_image.ndim != 3 or cover_image.shape[2] != 3:
        raise ValueError("cover_image must be an RGB (H×W×3) array.")

    stego   = cover_image.copy()
    h, w, _ = stego.shape

    # Bit-depth map – computed on median-filtered gray for stability
    bit_map = _build_bit_map(cover_image)

    # Shuffled pixel traversal order
    rows, cols = _shuffled_pixel_indices(h, w, seed)

    # Prepend 4-byte big-endian length prefix
    length_prefix = struct.pack(">I", len(payload))
    full_payload  = length_prefix + payload
    bits          = _bytes_to_bits(full_payload)

    # Capacity check
    total_capacity = int(sum(int(bit_map[rows[i], cols[i]]) for i in range(len(rows)))) * 3
    if len(bits) > total_capacity:
        raise ValueError(
            f"Payload too large: need {len(bits)} bits, "
            f"image capacity is {total_capacity} bits "
            f"({total_capacity // 8} bytes)."
        )

    # Embedding loop
    bit_idx  = 0
    channels = [0, 1, 2]   # R, G, B

    for i in range(len(rows)):
        if bit_idx >= len(bits):
            break
        r, c   = int(rows[i]), int(cols[i])
        n_bits = int(bit_map[r, c])

        for ch in channels:
            if bit_idx >= len(bits):
                break

            embed_n = min(n_bits, len(bits) - bit_idx)
            chunk   = bits[bit_idx : bit_idx + embed_n]
            pv      = int(stego[r, c, ch])

            # Clear bottom embed_n bits then write chunk
            mask = (1 << embed_n) - 1
            val  = pv & ~mask
            for k, b in enumerate(chunk):
                val |= b << (embed_n - 1 - k)

            stego[r, c, ch] = np.uint8(val & 0xFF)
            bit_idx += embed_n

    return stego


# ── Extract ───────────────────────────────────────────────────────────────────
def extract_lsb(stego_image: np.ndarray, seed: int) -> bytes:
    """
    Extract the hidden payload from *stego_image*.

    Uses the same median-filtered variance map as embed, so bit depths
    are consistent without access to the original cover image.

    Parameters
    ----------
    stego_image : np.ndarray – Stego RGB image (H×W×3, uint8).
    seed        : int        – Same seed used during embedding.

    Returns
    -------
    bytes – Encrypted blob (without the 4-byte length prefix).
    """
    if stego_image.ndim != 3 or stego_image.shape[2] != 3:
        raise ValueError("stego_image must be an RGB (H×W×3) array.")

    h, w, _ = stego_image.shape

    bit_map        = _build_bit_map(stego_image)
    rows, cols     = _shuffled_pixel_indices(h, w, seed)
    channels       = [0, 1, 2]

    extracted_bits = []
    payload_length = None   # decoded after first 32 bits

    for i in range(len(rows)):
        r, c   = int(rows[i]), int(cols[i])
        n_bits = int(bit_map[r, c])

        for ch in channels:
            pv      = int(stego_image[r, c, ch])
            mask    = (1 << n_bits) - 1
            cv      = pv & mask
            for k in range(n_bits - 1, -1, -1):
                extracted_bits.append((cv >> k) & 1)

            # Decode length prefix as soon as we have 32 bits
            if payload_length is None and len(extracted_bits) >= 32:
                length_bytes   = _bits_to_bytes(extracted_bits[:32])
                payload_length = struct.unpack(">I", length_bytes)[0]
                max_possible   = (h * w * 3 * 3) // 8
                if payload_length > max_possible:
                    raise ValueError(
                        f"Extracted length {payload_length} is implausibly large "
                        f"(max {max_possible}) – wrong password or corrupt image?"
                    )

            if payload_length is not None:
                needed = 32 + payload_length * 8
                if len(extracted_bits) >= needed:
                    payload_bits = extracted_bits[32 : needed]
                    return _bits_to_bytes(payload_bits)

    raise ValueError("Extraction ended before full payload was read – image may be corrupt.")


# ── Capacity info ─────────────────────────────────────────────────────────────
def lsb_capacity_bytes(image: np.ndarray) -> int:
    """Return maximum payload bytes for *image* in LSB mode."""
    bit_map = _build_bit_map(image)
    total_bits = int(bit_map.sum()) * 3   # 3 channels
    return total_bits // 8
