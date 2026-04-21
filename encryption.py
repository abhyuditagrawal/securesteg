"""
encryption.py
─────────────────────────────────────────────────────────────────────────────
AES-256-CBC encryption / decryption with PBKDF2-HMAC-SHA256 key derivation.

Pipeline
  password + salt  ──► PBKDF2  ──► 32-byte key
  plaintext        ──► AES-256-CBC (random IV)  ──► ciphertext blob
  blob layout: [16-byte salt | 16-byte IV | ciphertext]
─────────────────────────────────────────────────────────────────────────────
"""

import os
import struct
import hashlib
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives import padding as sym_padding
from cryptography.hazmat.backends import default_backend

# ── Constants ────────────────────────────────────────────────────────────────
SALT_SIZE       = 16          # bytes
IV_SIZE         = 16          # bytes (AES block size)
KEY_SIZE        = 32          # bytes → AES-256
PBKDF2_ITERS    = 310_000     # OWASP 2023 recommendation for PBKDF2-SHA256
HEADER_MAGIC    = b"STEG"     # 4-byte magic to verify correct decryption


# ── Key Derivation ────────────────────────────────────────────────────────────
def derive_key(password: str, salt: bytes) -> bytes:
    """
    Derive a 32-byte AES key from *password* using PBKDF2-HMAC-SHA256.

    Parameters
    ----------
    password : str   – User-supplied passphrase.
    salt     : bytes – 16-byte random salt.

    Returns
    -------
    bytes – 32-byte derived key.
    """
    return hashlib.pbkdf2_hmac(
        hash_name   = "sha256",
        password    = password.encode("utf-8"),
        salt        = salt,
        iterations  = PBKDF2_ITERS,
        dklen       = KEY_SIZE,
    )


def derive_seed(password: str, salt: bytes) -> int:
    """
    Derive a deterministic integer seed for steganography pixel selection.
    Uses the same PBKDF2 parameters but a different purpose byte appended to
    the password so the seed is independent from the encryption key.

    Returns
    -------
    int – 64-bit seed value.
    """
    raw = hashlib.pbkdf2_hmac(
        hash_name   = "sha256",
        password    = (password + ":steg_seed").encode("utf-8"),
        salt        = salt,
        iterations  = PBKDF2_ITERS,
        dklen       = 8,
    )
    return struct.unpack(">Q", raw)[0]


# ── Encryption ────────────────────────────────────────────────────────────────
def encrypt_message(plaintext: str, password: str) -> bytes:
    """
    Encrypt *plaintext* with AES-256-CBC.

    Returns a single blob:
        [HEADER_MAGIC (4 B)] [salt (16 B)] [IV (16 B)] [ciphertext]

    Parameters
    ----------
    plaintext : str – Message to protect.
    password  : str – User passphrase.

    Returns
    -------
    bytes – Full encrypted blob ready for embedding.
    """
    if not plaintext:
        raise ValueError("Plaintext message cannot be empty.")
    if not password:
        raise ValueError("Password cannot be empty.")

    salt = os.urandom(SALT_SIZE)
    iv   = os.urandom(IV_SIZE)
    key  = derive_key(password, salt)

    # PKCS7 padding to align to AES block boundary
    padder    = sym_padding.PKCS7(128).padder()
    padded    = padder.update(HEADER_MAGIC + plaintext.encode("utf-8")) + padder.finalize()

    cipher    = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    encryptor = cipher.encryptor()
    ciphertext = encryptor.update(padded) + encryptor.finalize()

    return salt + iv + ciphertext


# ── Decryption ────────────────────────────────────────────────────────────────
def decrypt_message(blob: bytes, password: str) -> str:
    """
    Reverse of *encrypt_message*.  Validates the magic header to detect wrong
    passwords early and raise a meaningful error.

    Parameters
    ----------
    blob     : bytes – Blob extracted from stego image.
    password : str   – User passphrase.

    Returns
    -------
    str – Recovered plaintext message.

    Raises
    ------
    ValueError – If the password is wrong or data is corrupt.
    """
    if len(blob) < SALT_SIZE + IV_SIZE + 16:
        raise ValueError("Extracted data blob is too short to be valid.")

    salt       = blob[:SALT_SIZE]
    iv         = blob[SALT_SIZE : SALT_SIZE + IV_SIZE]
    ciphertext = blob[SALT_SIZE + IV_SIZE :]
    key        = derive_key(password, salt)

    cipher    = Cipher(algorithms.AES(key), modes.CBC(iv), backend=default_backend())
    decryptor = cipher.decryptor()

    try:
        padded = decryptor.update(ciphertext) + decryptor.finalize()
        unpadder = sym_padding.PKCS7(128).unpadder()
        raw = unpadder.update(padded) + unpadder.finalize()
    except Exception:
        raise ValueError("Decryption failed – wrong password or corrupted data.")

    if not raw.startswith(HEADER_MAGIC):
        raise ValueError("Magic header mismatch – wrong password or corrupted data.")

    return raw[len(HEADER_MAGIC):].decode("utf-8")


# ── Utility ───────────────────────────────────────────────────────────────────
def get_salt_from_blob(blob: bytes) -> bytes:
    """Extract the salt from an encrypted blob (first 16 bytes)."""
    return blob[:SALT_SIZE]


def blob_bit_length(blob: bytes) -> int:
    """Return the total number of bits needed to embed *blob* including a
    4-byte length prefix that the steganography layer prepends."""
    return (4 + len(blob)) * 8
