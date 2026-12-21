"""Integration smoke tests (AppTest across all 5 tabs + state persistence) & perf baseline.

Traces: REQ-UI-001, REQ-PERF-001, OPS-BUILD-001
"""
from __future__ import annotations

from pathlib import Path
import time
import unittest
import numpy as np
from streamlit.testing.v1 import AppTest

from math_core import generate_sample, rate_distortion_sweep, reconstruct_rank_k, svd_fast

ROOT = Path(__file__).resolve().parents[1]


class TestIntegrationAndPerf(unittest.TestCase):
    def test_streamlit_tabs_state_and_wipe_req_ui_001(self) -> None:
        # traces: REQ-UI-001
        at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=60)
        at.run()
        self.assertFalse(at.exception, msg=f"Initial render raised: {at.exception}")

        # Verify k is preserved when switching color space on the same image.
        at.slider(key="k").set_value(42).run()
        at.selectbox(key="color_mode").set_value("YCbCr").run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["k"], 42)
        at.selectbox(key="color_mode").set_value("RGB").run()
        self.assertEqual(at.session_state["k"], 42)

        for tab_name in (
            "Live Compressor",
            "SVD Math Engine",
            "RGB vs YCbCr",
            "SVD vs 2D-DCT",
            "Derivations & Viva",
        ):
            at.radio(key="active_tab").set_value(tab_name).run()
            self.assertFalse(at.exception, msg=f"Tab {tab_name!r} raised: {at.exception}")

        at.radio(key="active_tab").set_value("Live Compressor").run()
        at.radio(key="view_mode").set_value("Wipe Curtain").run()
        self.assertFalse(at.exception)

        at.selectbox(key="sample_name").set_value("Typography & Grid").run()
        self.assertFalse(at.exception)

        at.selectbox(key="max_dim").set_value(128).run()
        self.assertFalse(at.exception)
        self.assertLessEqual(at.session_state["k"], 128)

    def test_fixed_workload_perf_measurement_req_perf_001(self) -> None:
        # traces: REQ-PERF-001
        sample = generate_sample("Synthetic Landscape", size=320)
        gray = sample.gray.astype(np.float64)
        res = svd_fast(gray)
        _ = reconstruct_rank_k(res, 30)

        svd_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            res = svd_fast(gray)
            svd_times.append((time.perf_counter() - t0) * 1000.0)

        recon_times = []
        for _ in range(5):
            t0 = time.perf_counter()
            raw, clip = reconstruct_rank_k(res, 30)
            self.assertEqual(raw.shape, (320, 320))
            self.assertEqual(clip.dtype, np.uint8)
            recon_times.append((time.perf_counter() - t0) * 1000.0)

        t0 = time.perf_counter()
        rd = rate_distortion_sweep(sample.gray, res)
        rd_ms = (time.perf_counter() - t0) * 1000.0

        self.assertEqual(set(rd.keys()), {"svd", "dct", "jpeg"})
        self.assertGreater(len(rd["svd"]["bpp"]), 5)
        self.assertGreater(len(rd["dct"]["bpp"]), 5)
        self.assertGreater(len(rd["jpeg"]["bpp"]), 5)
        print(
            f"\n[PERF 320x320 gray] svd_median={np.median(svd_times):.1f}ms, "
            f"recon_k30_median={np.median(recon_times):.2f}ms, rd_3way_sweep={rd_ms:.1f}ms"
        )

    def test_streamlit_config_enforces_loopback_and_xsrf_ops_build_001(self) -> None:
        # traces: OPS-BUILD-001, SEC-UI-001
        cfg_text = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('address = "127.0.0.1"', cfg_text)
        self.assertIn("enableXsrfProtection = true", cfg_text)


if __name__ == "__main__":
    unittest.main()
