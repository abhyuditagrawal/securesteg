"""
stego_dct.py
─────────────────────────────────────────────────────────────────────────────
Frequency-Domain Steganography using Discrete Cosine Transform (DCT)

Design
  • The image is converted to YCrCb colour space and data is embedded only
    into the Y (luminance) channel, matching JPEG's own approach and giving
    maximum capacity without visible colour shift.
  • Each 8×8 luma block is DCT-transformed (same as JPEG).
  • Only *mid-frequency* coefficients (zig-zag indices 10–40) are modified,
    avoiding:
      – Low frequencies  → visible blocking artefacts
      – High frequencies → wiped out by JPEG-like quantisation
  • Quantisation index modulation (QIM) is used: each coefficient is
    quantised to the nearest even or odd multiple of *DELTA* to encode a
    0 or 1 respectively.  This is far more robust than simple ±1 tweaks.
  • Coefficient selection within each block is deterministically shuffled
    using a key-derived seed so an attacker cannot locate the carrier
    coefficients without the password.
  • A 32-bit length prefix is embedded first, then the payload bits.
─────────────────────────────────────────────────────────────────────────────
"""

import struct
import math
import numpy as np
import cv2

# ── Constants ─────────────────────────────────────────────────────────────────
BLOCK_SIZE   = 8
DELTA        = 25.0          # QIM step – larger = more robust, more distortion
# Zig-zag scan order for an 8×8 DCT block (standard JPEG order)
_ZIGZAG_IDX  = [
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
]
# Mid-frequency zig-zag positions (indices 10 to 40 inclusive)
MID_FREQ_ZZ  = _ZIGZAG_IDX[10:41]  # 31 candidates per block

def _zz_to_rc(zz: int):
    """Convert flat zig-zag index to (row, col) within an 8×8 block."""
    row = zz // BLOCK_SIZE
    col = zz %  BLOCK_SIZE
    return row, col


# ── Bit-stream helpers ────────────────────────────────────────────────────────
def _bytes_to_bits(data: bytes):
    bits = []
    for byte in data:
        for i in range(7, -1, -1):
            bits.append((byte >> i) & 1)
    return bits


def _bits_to_bytes(bits):
    out = bytearray()
    for i in range(0, len(bits), 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | (bits[i + j] if i + j < len(bits) else 0)
        out.append(byte)
    return bytes(out)


# ── Per-block coefficient selection ──────────────────────────────────────────
def _block_coeff_order(seed: int, block_id: int):
    """
    Shuffle MID_FREQ_ZZ positions for block *block_id* using a block-specific
    sub-seed derived from the master seed.  Returns a list of zig-zag indices.
    """
    rng    = np.random.default_rng([seed, block_id])
    order  = list(MID_FREQ_ZZ)
    rng.shuffle(order)
    return order


# ── QIM embed / extract ───────────────────────────────────────────────────────
def _qim_embed(coeff: float, bit: int, delta: float = DELTA) -> float:
    """Quantise *coeff* so that it encodes *bit* (0 → even, 1 → odd multiple)."""
    q = round(coeff / delta)
    if (q % 2) != bit:
        # Flip to nearest quantised value encoding the correct bit
        # Choose direction that minimises distortion
        q_up   = q + 1
        q_down = q - 1
        target = q_up if abs(q_up * delta - coeff) < abs(q_down * delta - coeff) else q_down
        q      = target
    return q * delta


def _qim_extract(coeff: float, delta: float = DELTA) -> int:
    """Extract the embedded bit from *coeff*."""
    q = round(coeff / delta)
    return abs(q) % 2


# ── Image  ────────────────────────────────────────────────────────────────────
def _pad_image(img: np.ndarray) -> np.ndarray:
    """Pad image so that height and width are multiples of BLOCK_SIZE."""
    h, w = img.shape[:2]
    ph   = (BLOCK_SIZE - h % BLOCK_SIZE) % BLOCK_SIZE
    pw   = (BLOCK_SIZE - w % BLOCK_SIZE) % BLOCK_SIZE
    if ph or pw:
        img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_REFLECT)
    return img


# ── Embed ─────────────────────────────────────────────────────────────────────
def embed_dct(cover_image: np.ndarray, payload: bytes, seed: int) -> np.ndarray:
    """
    Embed *payload* into *cover_image* using QIM in the DCT domain.

    Parameters
    ----------
    cover_image : np.ndarray – RGB image (H×W×3, uint8).
    payload     : bytes      – Encrypted blob to hide.
    seed        : int        – RNG seed derived from password.

    Returns
    -------
    np.ndarray – Stego image clipped to uint8 (same original spatial size).

    Raises
    ------
    ValueError – If payload does not fit in the image.
    """
    if cover_image.ndim != 3 or cover_image.shape[2] != 3:
        raise ValueError("cover_image must be an RGB (H×W×3) array.")

    orig_h, orig_w = cover_image.shape[:2]
    img_padded     = _pad_image(cover_image)
    h, w           = img_padded.shape[:2]

    # Work in YCrCb; embed only in luma (Y)
    ycrcb  = cv2.cvtColor(img_padded, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    Y      = ycrcb[:, :, 0]

    n_blocks_h = h // BLOCK_SIZE
    n_blocks_w = w // BLOCK_SIZE
    total_blocks = n_blocks_h * n_blocks_w
    max_bits     = total_blocks * len(MID_FREQ_ZZ)  # upper bound

    # Build payload with length prefix
    length_prefix = struct.pack(">I", len(payload))
    full_payload  = length_prefix + payload
    bits          = _bytes_to_bits(full_payload)

    if len(bits) > max_bits:
        raise ValueError(
            f"Payload too large for DCT embedding: need {len(bits)} bits, "
            f"capacity ≈ {max_bits} bits ({max_bits // 8} bytes)."
        )

    bit_idx = 0

    for bi in range(n_blocks_h):
        for bj in range(n_blocks_w):
            if bit_idx >= len(bits):
                break
            block_id = bi * n_blocks_w + bj
            r0, c0   = bi * BLOCK_SIZE, bj * BLOCK_SIZE
            block    = Y[r0:r0 + BLOCK_SIZE, c0:c0 + BLOCK_SIZE]
            dct_blk  = cv2.dct(block)

            coeff_order = _block_coeff_order(seed, block_id)
            for zz in coeff_order:
                if bit_idx >= len(bits):
                    break
                row, col = _zz_to_rc(zz)
                dct_blk[row, col] = _qim_embed(dct_blk[row, col], bits[bit_idx])
                bit_idx += 1

            Y[r0:r0 + BLOCK_SIZE, c0:c0 + BLOCK_SIZE] = cv2.idct(dct_blk)

    ycrcb[:, :, 0] = Y
    stego_padded   = cv2.cvtColor(np.clip(ycrcb, 0, 255).astype(np.uint8), cv2.COLOR_YCrCb2RGB)
    return stego_padded[:orig_h, :orig_w]


# ── Extract ───────────────────────────────────────────────────────────────────
def extract_dct(stego_image: np.ndarray, seed: int) -> bytes:
    """
    Extract the hidden payload from *stego_image* (DCT mode).

    Parameters
    ----------
    stego_image : np.ndarray – Stego RGB image (H×W×3, uint8).
    seed        : int        – Same seed used during embedding.

    Returns
    -------
    bytes – Recovered encrypted blob.
    """
    if stego_image.ndim != 3 or stego_image.shape[2] != 3:
        raise ValueError("stego_image must be an RGB (H×W×3) array.")

    img_padded = _pad_image(stego_image)
    h, w       = img_padded.shape[:2]

    ycrcb = cv2.cvtColor(img_padded, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    Y     = ycrcb[:, :, 0]

    n_blocks_h = h // BLOCK_SIZE
    n_blocks_w = w // BLOCK_SIZE

    extracted_bits = []
    payload_length = None

    for bi in range(n_blocks_h):
        for bj in range(n_blocks_w):
            block_id = bi * n_blocks_w + bj
            r0, c0   = bi * BLOCK_SIZE, bj * BLOCK_SIZE
            block    = Y[r0:r0 + BLOCK_SIZE, c0:c0 + BLOCK_SIZE]
            dct_blk  = cv2.dct(block)

            coeff_order = _block_coeff_order(seed, block_id)
            for zz in coeff_order:
                row, col = _zz_to_rc(zz)
                extracted_bits.append(_qim_extract(dct_blk[row, col]))

                # Decode length after 32 bits
                if payload_length is None and len(extracted_bits) >= 32:
                    length_bytes   = _bits_to_bytes(extracted_bits[:32])
                    payload_length = struct.unpack(">I", length_bytes)[0]
                    if payload_length > (h * w * 3) // 8:
                        raise ValueError("Extracted length implausibly large – wrong seed?")

                if payload_length is not None:
                    needed = 32 + payload_length * 8
                    if len(extracted_bits) >= needed:
                        payload_bits = extracted_bits[32:needed]
                        return _bits_to_bytes(payload_bits)

    raise ValueError("Extraction ended early – stego image may be corrupted.")


# ── Capacity info ─────────────────────────────────────────────────────────────
def dct_capacity_bytes(image: np.ndarray) -> int:
    """Return maximum payload bytes for *image* in DCT mode (rough estimate)."""
    img_padded = _pad_image(image)
    h, w       = img_padded.shape[:2]
    blocks     = (h // BLOCK_SIZE) * (w // BLOCK_SIZE)
    return (blocks * len(MID_FREQ_ZZ)) // 8
