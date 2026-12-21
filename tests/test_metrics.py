"""Unit tests for pure-NumPy quality metrics and separated SVD norm checks.

Traces: REQ-MATH-007, DERIVED-MATH-001
"""
from __future__ import annotations

import math
import unittest
import numpy as np

from math_core import (
    bits_per_pixel,
    compute_image_metrics,
    compute_svd_norm_check,
    error_map,
    generate_sample,
    max_abs_error,
    mse,
    psnr,
    reconstruct_rank_k,
    rmse,
    ssim,
    svd_fast,
)


class TestMetrics(unittest.TestCase):
    def test_identical_and_uint8_wraparound_safety_req_math_007(self) -> None:
        # traces: REQ-MATH-007
        a = np.array([[0, 255], [10, 200]], dtype=np.uint8)
        b = np.array([[255, 0], [20, 190]], dtype=np.uint8)
        self.assertEqual(mse(a, a), 0.0)
        self.assertEqual(rmse(a, a), 0.0)
        self.assertTrue(math.isinf(psnr(a, a)))
        expected_mse = (255**2 + 255**2 + 10**2 + 10**2) / 4.0
        self.assertAlmostEqual(mse(a, b), expected_mse, places=9)
        self.assertEqual(max_abs_error(a, b), 255.0)
        im = compute_image_metrics(a, b)
        self.assertAlmostEqual(im.psnr, 10.0 * math.log10((255.0**2) / expected_mse), places=9)
        self.assertEqual(im.max_abs_err, 255.0)

    def test_ssim_identical_small_and_constant_req_math_007(self) -> None:
        # traces: REQ-MATH-007, DERIVED-MATH-001
        rng = np.random.default_rng(5)
        img = rng.integers(0, 256, size=(64, 64), dtype=np.uint8)
        self.assertAlmostEqual(ssim(img, img), 1.0, places=9)
        noisy = np.clip(img.astype(np.float64) + rng.normal(0, 20, size=img.shape), 0, 255).astype(np.uint8)
        self.assertTrue(-1.0 <= ssim(img, noisy) < 0.98)

        for shape in ((1, 1), (2, 2), (5, 5, 3)):
            tiny = rng.integers(0, 256, size=shape, dtype=np.uint8)
            self.assertAlmostEqual(ssim(tiny, tiny), 1.0, places=9)
        self.assertAlmostEqual(ssim(np.zeros((32, 32), dtype=np.uint8), np.zeros((32, 32), dtype=np.uint8)), 1.0, places=9)

    def test_error_map_max_vs_mean_and_norm_check_req_math_007(self) -> None:
        # traces: REQ-MATH-007
        a = np.zeros((4, 4, 3), dtype=np.uint8)
        b = np.zeros((4, 4, 3), dtype=np.uint8)
        b[:, :, 0] = 30
        np.testing.assert_array_equal(error_map(a, b, gain=2.0, reduce="max"), np.full((4, 4), 60, dtype=np.uint8))
        np.testing.assert_array_equal(error_map(a, b, gain=2.0, reduce="mean"), np.full((4, 4), 20, dtype=np.uint8))
        self.assertAlmostEqual(bits_per_pixel(100, 10, 10), 8.0, places=9)

        sample = generate_sample("Geometric Emblem", size=64)
        res = svd_fast(sample.gray)
        raw, _ = reconstruct_rank_k(res, 10)
        nc = compute_svd_norm_check("Grayscale", (sample.gray.astype(np.float64),), (raw,), (res,), (10,))
        self.assertLess(nc.frob_gap, 1e-10)
        self.assertLess(abs(nc.spec_actual - nc.spec_theory), 1e-10)


if __name__ == "__main__":
    unittest.main()
