"""Unit tests for SVD accuracy, CGS2 Power Iteration, Randomized SVD, Eckart-Young, & break-even.

Traces: REQ-MATH-001, REQ-MATH-002, REQ-MATH-003, REQ-MATH-004, REQ-MATH-008
"""
from __future__ import annotations

import math
import unittest
import numpy as np

from math_core import (
    break_even_max_k,
    eckart_young_table,
    generate_sample,
    pack_ckz,
    rank_one_layer,
    reconstruct_rank_k,
    solve_optimal_k,
    storage_accounting,
    svd_fast,
    svd_power_iteration,
    svd_randomized,
)


class TestSVDMath(unittest.TestCase):
    def test_textbook_2x2_svd_exact_req_math_001(self) -> None:
        # traces: REQ-MATH-001
        a = np.array([[3.0, 2.0], [2.0, 3.0]], dtype=np.float64)
        res = svd_fast(a)
        np.testing.assert_allclose(res.S, [5.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(res.U.T @ res.U, np.eye(2), atol=1e-12)
        np.testing.assert_allclose(res.Vt @ res.Vt.T, np.eye(2), atol=1e-12)
        raw, _ = reconstruct_rank_k(res, 2)
        np.testing.assert_allclose(raw, a, atol=1e-12)

    def test_rectangular_svd_orthonormality_and_layers_req_math_001(self) -> None:
        # traces: REQ-MATH-001
        rng = np.random.default_rng(11)
        for shape in ((40, 25), (22, 55)):
            a = rng.uniform(0.0, 255.0, size=shape)
            res = svd_fast(a)
            r = min(shape)
            self.assertEqual(res.rank, r)
            self.assertTrue(np.all(np.diff(res.S) <= 1e-12))
            self.assertLess(np.max(np.abs(res.U.T @ res.U - np.eye(r))), 1e-12)
            self.assertLess(np.max(np.abs(res.Vt @ res.Vt.T - np.eye(r))), 1e-12)
            raw, _ = reconstruct_rank_k(res, r)
            self.assertLess(np.linalg.norm(a - raw, "fro") / np.linalg.norm(a, "fro"), 1e-12)
            sum_layers = sum(rank_one_layer(res, i) for i in range(1, r + 1))
            self.assertLess(np.linalg.norm(a - sum_layers, "fro"), 1e-10)

    def test_power_iteration_cgs2_accuracy_and_orthogonality_req_math_002(self) -> None:
        # traces: REQ-MATH-002
        sample = generate_sample("Synthetic Landscape", size=96)
        patch = sample.gray[16:32, 24:40].astype(np.float64)
        ref = svd_fast(patch)
        pi = svd_power_iteration(patch, k=6, tol=1e-10, max_iter=500, seed=42)
        self.assertEqual(pi.U.shape, (16, 6))
        self.assertEqual(pi.Vt.shape, (6, 16))
        self.assertLess(np.max(np.abs(pi.U.T @ pi.U - np.eye(6))), 1e-12)
        self.assertLess(np.max(np.abs(pi.Vt @ pi.Vt.T - np.eye(6))), 1e-12)
        np.testing.assert_allclose(pi.S, ref.S[:6], atol=1e-6)
        ref_rec, _ = reconstruct_rank_k(ref, 6)
        rel_err = np.linalg.norm(ref_rec - (pi.U * pi.S) @ pi.Vt, "fro") / np.linalg.norm(ref_rec, "fro")
        self.assertLess(rel_err, 1e-7)

    def test_randomized_svd_matches_hmt_bound_and_exact_low_rank_req_math_008(self) -> None:
        # traces: REQ-MATH-008
        # 1. Exact recovery on a strictly rank-16 matrix.
        rng = np.random.default_rng(7)
        low_rank = rng.standard_normal((80, 16)) @ rng.standard_normal((16, 60))
        exact_r = svd_randomized(low_rank, k=16, oversample=8, power_iters=2, seed=42)
        self.assertLess(np.linalg.norm(low_rank - (exact_r.U * exact_r.S) @ exact_r.Vt, "fro"), 1e-10)

        # 2. HMT (2011) residual bound vs Eckart-Young optimum on structured image.
        sample = generate_sample("Geometric Emblem", size=128)
        a = sample.gray.astype(np.float64)
        ref = svd_fast(a)
        rsvd = svd_randomized(a, k=16, oversample=10, power_iters=2, seed=42)
        self.assertEqual(rsvd.U.shape, (128, 16))
        self.assertEqual(rsvd.Vt.shape, (16, 128))
        self.assertLess(np.max(np.abs(rsvd.U.T @ rsvd.U - np.eye(16))), 1e-11)
        self.assertLess(np.max(np.abs(rsvd.Vt @ rsvd.Vt.T - np.eye(16))), 1e-11)
        ref_rec, _ = reconstruct_rank_k(ref, 16)
        opt_err = float(np.linalg.norm(a - ref_rec, "fro"))
        got_err = float(np.linalg.norm(a - (rsvd.U * rsvd.S) @ rsvd.Vt, "fro"))
        self.assertLessEqual(got_err / opt_err, 1.01)
        self.assertLess(float(np.max(np.abs(ref.S[:8] - rsvd.S[:8]) / ref.S[:8])), 1e-4)

    def test_eckart_young_theorem_and_baseline_req_math_003(self) -> None:
        # traces: REQ-MATH-003
        sample = generate_sample("Geometric Emblem", size=96)
        a = sample.gray.astype(np.float64)
        res = svd_fast(a)
        rows = eckart_young_table(a, res, [1, 4, 12, 30, 96], seed=123)
        for row in rows:
            self.assertTrue(row.verified)
            self.assertLess(row.frob_gap, 1e-10)
            self.assertLess(abs(row.spec_actual_raw - row.spec_theory), 1e-10)
            self.assertLessEqual(row.frob_actual_raw, row.random_baseline_frob + 1e-10)
        self.assertLess(rows[-1].frob_actual_raw, 1e-10)
        self.assertEqual(rows[-1].spec_theory, 0.0)

    def test_exact_integer_break_even_and_auto_k_binary_search_req_math_004(self) -> None:
        # traces: REQ-MATH-004
        for m, n in ((256, 256), (512, 512), (120, 200), (99, 131), (10, 10)):
            k_max = break_even_max_k(m, n)
            self.assertLess(k_max * (m + n + 1), m * n)
            self.assertGreaterEqual((k_max + 1) * (m + n + 1), m * n)
            self.assertFalse(storage_accounting(m, n, [k_max]).is_expanding)
            self.assertTrue(storage_accounting(m, n, [k_max + 1]).is_expanding)

        sample = generate_sample("Synthetic Landscape", size=96)
        res = svd_fast(sample.gray)
        k95 = solve_optimal_k([res], 96, 96, "energy_pct", 95.0)
        self.assertGreaterEqual(res.energy_cumsum[k95 - 1], 0.95)
        if k95 > 1:
            self.assertLess(res.energy_cumsum[k95 - 2], 0.95)

        k30 = solve_optimal_k([res], 96, 96, "psnr_db", 30.0)
        mse_val = res.tail_sq_sum[k30] / (96 * 96)
        if mse_val > 0.0:
            self.assertGreaterEqual(10.0 * math.log10((255.0 ** 2) / mse_val), 30.0)

        target_kb = 4.0
        k_kb = solve_optimal_k([res], 96, 96, "max_kb", target_kb, bits=8, color_mode="GRAY")
        actual_bytes = len(pack_ckz([res], [k_kb], bits=8, color_mode="GRAY"))
        self.assertLessEqual(actual_bytes, int(target_kb * 1024))
        if k_kb < res.rank:
            next_bytes = len(pack_ckz([res], [k_kb + 1], bits=8, color_mode="GRAY"))
            self.assertGreater(next_bytes, int(target_kb * 1024))

    def test_checkerboard_rank_two_req_math_001(self) -> None:
        # traces: REQ-MATH-001
        cb = generate_sample("Checkerboard & Stripes", size=96)
        res = svd_fast(cb.gray)
        self.assertGreater(res.energy_cumsum[1], 0.999999)
        _, clipped = reconstruct_rank_k(res, 2)
        np.testing.assert_array_equal(clipped, cb.gray)


if __name__ == "__main__":
    unittest.main()
