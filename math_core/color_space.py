"""Full-range JPEG BT.601 color-space transforms & equal-budget rank allocation.

Traces: REQ-MATH-006
"""
from __future__ import annotations

import numpy as np

RGB_TO_YCBCR = np.array(
    [
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312],
    ],
    dtype=np.float64,
)
YCBCR_TO_RGB = np.linalg.inv(RGB_TO_YCBCR)
RGB_TO_YCBCR.setflags(write=False)
YCBCR_TO_RGB.setflags(write=False)

_CHROMA_OFFSET = np.array([0.0, 128.0, 128.0], dtype=np.float64)


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected RGB shape (m, n, 3), got {arr.shape}")
    return np.einsum("ij,hwj->hwi", RGB_TO_YCBCR, arr) + _CHROMA_OFFSET


def ycbcr_to_rgb(ycbcr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(ycbcr, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected YCbCr shape (m, n, 3), got {arr.shape}")
    raw = np.einsum("ij,hwj->hwi", YCBCR_TO_RGB, arr - _CHROMA_OFFSET)
    return raw, np.clip(np.rint(raw), 0.0, 255.0).astype(np.uint8)


def allocate_ycbcr_ranks(
    total_k_sum: int,
    max_rank: int,
    y_share_pct: float = 65.0,
) -> tuple[int, int, int]:
    """Split budget K into (k_Y, k_Cb, k_Cr) summing exactly to clamped K, each in [1, max_rank]."""
    if max_rank < 1:
        raise ValueError("max_rank must be >= 1")
    budget = int(np.clip(total_k_sum, 3, 3 * max_rank))
    share = float(np.clip(y_share_pct, 1.0, 98.0)) / 100.0

    # Reserve at least 1 rank per chroma channel and cap chroma sum at 2 * max_rank.
    min_y = max(1, budget - 2 * max_rank)
    max_y = min(max_rank, budget - 2)
    k_y = int(np.clip(round(budget * share), min_y, max_y))

    rem = budget - k_y
    k_cb = rem // 2
    k_cr = rem - k_cb
    return k_y, k_cb, k_cr
