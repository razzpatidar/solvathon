"""Pure-NumPy image quality metrics & separated transform-domain SVD norm checks.

Traces: REQ-MATH-007, DERIVED-MATH-001
"""
from __future__ import annotations

import math
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .types import ImageMetrics, SVDNormCheck, SVDResult


def mse(orig: np.ndarray, approx: np.ndarray) -> float:
    a = np.asarray(orig, dtype=np.float64)
    b = np.asarray(approx, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for MSE: {a.shape} vs {b.shape}")
    if a.size == 0:
        return 0.0
    diff = a - b
    return float(np.mean(diff * diff))


def rmse(orig: np.ndarray, approx: np.ndarray) -> float:
    return math.sqrt(mse(orig, approx))


def psnr(orig: np.ndarray, approx: np.ndarray, data_range: float = 255.0) -> float:
    if data_range <= 0.0:
        raise ValueError("data_range must be positive")
    err = mse(orig, approx)
    return math.inf if err == 0.0 else float(10.0 * math.log10((data_range * data_range) / err))


def max_abs_error(orig: np.ndarray, approx: np.ndarray) -> float:
    a = np.asarray(orig, dtype=np.float64)
    b = np.asarray(approx, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for max_abs_error: {a.shape} vs {b.shape}")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _gaussian_kernel_1d(window_size: int, sigma: float) -> np.ndarray:
    coords = np.arange(window_size, dtype=np.float64) - (window_size - 1) * 0.5
    kernel = np.exp(-0.5 * (coords / sigma) ** 2)
    return kernel / float(np.sum(kernel))


def _convolve_separable_reflect(plane: np.ndarray, kernel_1d: np.ndarray) -> np.ndarray:
    pad = len(kernel_1d) // 2
    padded = np.pad(plane, pad_width=pad, mode="reflect")
    horiz = sliding_window_view(padded, len(kernel_1d), axis=1) @ kernel_1d
    return sliding_window_view(horiz, len(kernel_1d), axis=0) @ kernel_1d


def _ssim_2d(a: np.ndarray, b: np.ndarray, data_range: float, window_size: int, sigma: float) -> float:
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    min_dim = min(a.shape)
    if min_dim < 3:
        mu_x, mu_y = float(np.mean(a)), float(np.mean(b))
        var_x = float(np.mean((a - mu_x) ** 2))
        var_y = float(np.mean((b - mu_y) ** 2))
        cov_xy = float(np.mean((a - mu_x) * (b - mu_y)))
        num = (2.0 * mu_x * mu_y + c1) * (2.0 * cov_xy + c2)
        den = (mu_x * mu_x + mu_y * mu_y + c1) * (var_x + var_y + c2)
        return float(np.clip(num / den, -1.0, 1.0))

    win = min(window_size, min_dim)
    if win % 2 == 0:
        win -= 1
    kernel = _gaussian_kernel_1d(max(3, win), sigma)

    mu_x = _convolve_separable_reflect(a, kernel)
    mu_y = _convolve_separable_reflect(b, kernel)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y

    var_x = np.maximum(0.0, _convolve_separable_reflect(a * a, kernel) - mu_x2)
    var_y = np.maximum(0.0, _convolve_separable_reflect(b * b, kernel) - mu_y2)
    cov_xy = _convolve_separable_reflect(a * b, kernel) - mu_xy

    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * cov_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (var_x + var_y + c2))
    return float(np.clip(np.mean(ssim_map), -1.0, 1.0))


def ssim(
    orig: np.ndarray,
    approx: np.ndarray,
    data_range: float = 255.0,
    window_size: int = 11,
    sigma: float = 1.5,
) -> float:
    if data_range <= 0.0:
        raise ValueError("data_range must be positive")
    a = np.asarray(orig, dtype=np.float64)
    b = np.asarray(approx, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for SSIM: {a.shape} vs {b.shape}")
    if a.ndim == 2:
        return _ssim_2d(a, b, data_range, window_size, sigma)
    if a.ndim == 3:
        return float(np.mean([_ssim_2d(a[:, :, c], b[:, :, c], data_range, window_size, sigma) for c in range(a.shape[2])]))
    raise ValueError(f"SSIM expects 2D or 3D array, got ndim={a.ndim}")


def error_map(orig: np.ndarray, approx: np.ndarray, gain: float = 5.0, reduce: str = "max") -> np.ndarray:
    a = np.asarray(orig, dtype=np.float64)
    b = np.asarray(approx, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch for error_map: {a.shape} vs {b.shape}")
    diff = np.abs(a - b)
    if diff.ndim == 3:
        diff = np.max(diff, axis=2) if reduce == "max" else np.mean(diff, axis=2)
    return np.clip(diff * float(gain), 0.0, 255.0).astype(np.uint8)


def bits_per_pixel(num_bytes: int, m: int, n: int) -> float:
    pixels = m * n
    return 0.0 if (pixels <= 0 or num_bytes < 0) else float((num_bytes * 8.0) / pixels)


def compute_image_metrics(displayed_orig: np.ndarray, displayed_approx: np.ndarray) -> ImageMetrics:
    err = mse(displayed_orig, displayed_approx)
    return ImageMetrics(
        mse=err,
        rmse=math.sqrt(err),
        psnr=math.inf if err == 0.0 else float(10.0 * math.log10((255.0 * 255.0) / err)),
        ssim=ssim(displayed_orig, displayed_approx),
        max_abs_err=max_abs_error(displayed_orig, displayed_approx),
    )


def compute_svd_norm_check(
    domain: str,
    orig_planes: list[np.ndarray] | tuple[np.ndarray, ...],
    recon_raw_planes: list[np.ndarray] | tuple[np.ndarray, ...],
    svds: tuple[SVDResult, ...],
    k_list: tuple[int, ...],
) -> SVDNormCheck:
    """Exact unclipped Eckart-Young verification strictly inside the SVD transform domain."""
    frob_sq_actual = 0.0
    frob_sq_theory = 0.0
    spec_actual = 0.0
    spec_theory = 0.0
    energy_vals: list[float] = []

    for orig_p, rec_p, res, kk in zip(orig_planes, recon_raw_planes, svds, k_list):
        diff = orig_p - rec_p
        frob_sq_actual += float(np.sum(diff * diff))
        frob_sq_theory += float(res.tail_sq_sum[kk])
        spec_actual = max(spec_actual, float(np.linalg.norm(diff, ord=2)) if diff.size else 0.0)
        spec_theory = max(spec_theory, float(res.S[kk]) if kk < res.rank else 0.0)
        energy_vals.append(float(res.energy_cumsum[kk - 1]) if kk >= 1 and res.rank > 0 else 0.0)

    fa = math.sqrt(frob_sq_actual)
    ft = math.sqrt(frob_sq_theory)
    return SVDNormCheck(
        domain=domain,
        frob_actual=fa,
        frob_theory=ft,
        frob_gap=abs(fa - ft),
        spec_actual=spec_actual,
        spec_theory=spec_theory,
        energy_retained=float(np.mean(energy_vals)) if energy_vals else 0.0,
    )
