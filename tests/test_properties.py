"""Property-based & boundary tests using deterministic seeds.

Traces: DERIVED-MATH-001, REQ-MATH-003, REQ-MATH-004, REQ-MATH-006
"""
from __future__ import annotations

import math
import unittest
import numpy as np

from math_core import (
    SAMPLE_NAMES,
    allocate_ycbcr_ranks,
    break_even_max_k,
    generate_sample,
    reconstruct_rank_k,
    rgb_to_ycbcr,
    storage_accounting,
    svd_fast,
    svd_power_iteration,
    svd_randomized,
    ycbcr_to_rgb,
)


class TestPropertiesAndBoundaries(unittest.TestCase):
    def test_zero_constant_and_1x1_matrices_derived_math_001(self) -> None:
        # traces: DERIVED-MATH-001
        for mat in (
            np.zeros((16, 16), dtype=np.float64),
            np.full((16, 16), 128.0, dtype=np.float64),
            np.array([[77.0]], dtype=np.float64),
            np.array([[0.0]], dtype=np.float64),
        ):
            res = svd_fast(mat)
            self.assertTrue(np.all(np.isfinite(res.energy_cumsum)))
            self.assertTrue(np.all(np.isfinite(res.tail_sq_sum)))
            raw, clip = reconstruct_rank_k(res, 1)
            self.assertTrue(np.all(np.isfinite(raw)))
            self.assertEqual(clip.dtype, np.uint8)

            pi = svd_power_iteration(mat, k=1, tol=1e-10, max_iter=100, seed=0)
            self.assertTrue(np.all(np.isfinite(pi.S)) and np.all(np.isfinite(pi.U)))

            rsvd = svd_randomized(mat, k=1, oversample=2, power_iters=1, seed=0)
            self.assertTrue(np.all(np.isfinite(rsvd.S)) and np.all(np.isfinite(rsvd.U)))

    def test_samples_are_immutable_derived_math_001(self) -> None:
        # traces: DERIVED-MATH-001
        for name in SAMPLE_NAMES:
            bundle = generate_sample(name, size=96)
            self.assertFalse(bundle.rgb.flags.writeable)
            self.assertFalse(bundle.gray.flags.writeable)
            self.assertEqual(bundle.rgb.shape, (96, 96, 3))

    def test_monotonic_energy_and_exact_tail_sweep_req_math_003(self) -> None:
        # traces: REQ-MATH-003, DERIVED-MATH-001
        rng = np.random.default_rng(2026)
        for trial in range(12):
            m, n = int(rng.integers(5, 45)), int(rng.integers(5, 45))
            a = rng.uniform(0.0, 255.0, size=(m, n))
            res = svd_fast(a)
            self.assertTrue(np.all(np.diff(res.energy_cumsum) >= -1e-12))
            self.assertAlmostEqual(float(res.energy_cumsum[-1]), 1.0, places=10)
            k = int(rng.integers(1, res.rank + 1))
            raw, _ = reconstruct_rank_k(res, k)
            self.assertLess(abs(float(np.linalg.norm(a - raw, "fro")) - math.sqrt(float(res.tail_sq_sum[k]))), 1e-9, msg=f"trial={trial}")

    def test_break_even_property_sweep_req_math_004(self) -> None:
        # traces: REQ-MATH-004
        rng = np.random.default_rng(99)
        for _ in range(30):
            m, n = int(rng.integers(2, 600)), int(rng.integers(2, 600))
            k_max = break_even_max_k(m, n)
            if k_max >= 1:
                self.assertFalse(storage_accounting(m, n, [k_max]).is_expanding)
            self.assertTrue(storage_accounting(m, n, [k_max + 1]).is_expanding)

    def test_ycbcr_property_sweep_req_math_006(self) -> None:
        # traces: REQ-MATH-006
        rng = np.random.default_rng(7)
        for _ in range(10):
            rgb = rng.integers(0, 256, size=(23, 37, 3), dtype=np.uint8)
            raw, clip = ycbcr_to_rgb(rgb_to_ycbcr(rgb))
            self.assertLess(np.max(np.abs(rgb.astype(np.float64) - raw)), 1e-10)
            np.testing.assert_array_equal(clip, rgb)
            total = int(rng.integers(3, 3 * 23 + 1))
            ky, kcb, kcr = allocate_ycbcr_ranks(total, 23, float(rng.uniform(10.0, 95.0)))
            self.assertEqual(ky + kcb + kcr, total)


if __name__ == "__main__":
    unittest.main()
