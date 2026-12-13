"""Keyed work shares: evidence that someone spent compute on a host inside one round."""

import hashlib

CONTEXT = b"rotating-work-v1"
NONCE_PATTERN = r"^[a-f0-9]{1,32}$"
MIN_DIFFICULTY = 1
MAX_DIFFICULTY = 32


def share_digest(secret: str, nonce: str) -> bytes:
    return hashlib.sha256(CONTEXT + secret.encode() + b":" + nonce.encode()).digest()


def leading_zero_bits(digest: bytes) -> int:
    total = 0
    for byte in digest:
        if byte:
            return total + 8 - byte.bit_length()
        total += 8
    return total


def meets_difficulty(secret: str, nonce: str, difficulty_bits: int) -> bool:
    """Check one share. The evaluator never searches for a share, it only verifies one."""
    if not (MIN_DIFFICULTY <= difficulty_bits <= MAX_DIFFICULTY):
        raise ValueError("Work difficulty is outside the supported range")
    return leading_zero_bits(share_digest(secret, nonce)) >= difficulty_bits


def solve_share(secret: str, difficulty_bits: int, *, start: int = 0, limit: int = 1 << 24) -> str:
    """Reference solver for workers and tests. Evaluator code has no reason to call it."""
    for counter in range(start, start + limit):
        nonce = format(counter, "x")
        if meets_difficulty(secret, nonce, difficulty_bits):
            return nonce
    raise ValueError("No share found within the attempt limit")
