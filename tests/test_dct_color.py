"""Unit tests for explicit 2D-DCT matrix, chroma table, real JPEG, and BT.601 color space.

Traces: REQ-MATH-005, REQ-MATH-006
"""
from __future__ import annotations

import unittest
import numpy as np

from math_core import (
    JPEG_CHROMA_Q50,
    JPEG_LUMINANCE_Q50,
    RGB_TO_YCBCR,
    YCBCR_TO_RGB,
    allocate_ycbcr_ranks,
    block_dct_compress,
    build_dct_matrix,
    crop_from_block,
    dct_basis_tiles,
    generate_sample,
    pad_to_block,
    psnr,
    real_jpeg_baseline,
    rgb_to_ycbcr,
    ycbcr_to_rgb,
)


class TestDCTAndColorSpace(unittest.TestCase):
    def test_dct_matrix_orthonormality_and_tiles_req_math_005(self) -> None:
        # traces: REQ-MATH-005
        d = build_dct_matrix(8)
        self.assertEqual(d.shape, (8, 8))
        self.assertLess(np.max(np.abs(d.T @ d - np.eye(8))), 1e-12)
        self.assertLess(np.max(np.abs(d @ d.T - np.eye(8))), 1e-12)
        self.assertEqual(JPEG_LUMINANCE_Q50.shape, (8, 8))
        self.assertEqual(JPEG_CHROMA_Q50.shape, (8, 8))
        tiles = dct_basis_tiles(8)
        self.assertEqual(tiles.shape, (64, 8, 8))
        self.assertLess(np.ptp(tiles[0]), 1e-12)

    def test_block_dct_odd_dims_chroma_and_jpeg_req_math_005(self) -> None:
        # traces: REQ-MATH-005
        sample = generate_sample("Synthetic Landscape", size=123)
        padded = pad_to_block(sample.gray, 8)
        self.assertEqual(padded.shape, (128, 128))
        np.testing.assert_array_equal(crop_from_block(padded, sample.gray.shape), sample.gray)

        exact = block_dct_compress(sample.gray, mode="exact", block_size=8)
        self.assertLess(np.linalg.norm(sample.gray.astype(np.float64) - exact.reconstructed_raw, "fro"), 1e-10)

        low_q = block_dct_compress(sample.gray, quality=15, mode="jpeg_quant")
        high_q = block_dct_compress(sample.gray, quality=85, mode="jpeg_quant")
        self.assertGreater(psnr(sample.gray, high_q.reconstructed_clipped), psnr(sample.gray, low_q.reconstructed_clipped))
        self.assertGreater(high_q.encoded_bytes, low_q.encoded_bytes)

        color_dct = block_dct_compress(sample.rgb, quality=45, mode="jpeg_quant", use_chroma_table=True)
        self.assertEqual(color_dct.reconstructed_clipped.shape, sample.rgb.shape)

        jpg_rec, jpg_bytes = real_jpeg_baseline(sample.gray, quality=45)
        self.assertEqual(jpg_rec.shape, sample.gray.shape)
        self.assertGreater(jpg_bytes, 100)
        self.assertGreater(psnr(sample.gray, jpg_rec), 25.0)

        lf = block_dct_compress(sample.gray, mode="low_freq", keep_coeffs=10)
        self.assertLess(lf.nz_ratio, 0.20)

    def test_rgb_ycbcr_roundtrip_and_rank_budget_req_math_006(self) -> None:
        # traces: REQ-MATH-006
        self.assertLess(np.max(np.abs(RGB_TO_YCBCR @ YCBCR_TO_RGB - np.eye(3))), 1e-12)
        sample = generate_sample("Synthetic Landscape", size=96)
        raw_rgb, clip_rgb = ycbcr_to_rgb(rgb_to_ycbcr(sample.rgb))
        self.assertLess(np.max(np.abs(sample.rgb.astype(np.float64) - raw_rgb)), 1e-10)
        np.testing.assert_array_equal(clip_rgb, sample.rgb)

        for total in (3, 10, 90, 200, 384):
            for share in (33.0, 50.0, 65.0, 80.0, 95.0):
                ky, kcb, kcr = allocate_ycbcr_ranks(total, max_rank=128, y_share_pct=share)
                self.assertEqual(ky + kcb + kcr, min(3 * 128, max(3, total)))
                self.assertTrue(1 <= ky <= 128 and 1 <= kcb <= 128 and 1 <= kcr <= 128)


if __name__ == "__main__":
    unittest.main()
