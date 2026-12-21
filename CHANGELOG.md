# Changelog

All notable changes to ChitraKala are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.0] - 2026-12-21

### Added
- Pure-NumPy mathematical core (`math_core/`) implementing:
  - Thin SVD (Golub-Reinsch via `np.linalg.svd`), two-sided Power Iteration with Kahan-Parlett CGS2 re-orthogonalization, and Randomized SVD (Halko-Martinsson-Tropp 2011).
  - Eckart-Young-Mirsky verification table with random orthonormal rank-`k` baseline comparison.
  - Exact integer break-even calculation `k_max = (m*n - 1) // (m + n + 1)` and `O(log r)` Auto-`k` search.
  - Custom `CKZ1` binary container (`math_core/codec.py`) with per-vector symmetric `int8`/`int16` quantization, CRC32 checksum, and bounded streaming `zlib` decompression.
  - Full-range BT.601 RGB/YCbCr conversion and exact-budget channel rank allocator.
  - Explicit `8x8` orthonormal 2D-DCT matrix, ISO/IEC 10918-1 Table K.1/K.2 quantization tables, band-grouped zigzag `zlib` packing, and real `libjpeg` comparison baseline.
  - Float64 MSE, RMSE, PSNR, `L_inf` max error, separable Gaussian-window SSIM, and separated transform-domain norm checks.
  - Six offline procedural test images (`Synthetic Landscape`, `Geometric Emblem`, `Typography & Grid`, `Checkerboard & Stripes`, `Zone Plate Chart`, `White Noise Control`) with read-only arrays.
- Hardened untrusted input guards: 15 MB upload cap, PNG/JPEG/BMP/WEBP allowlist, 25 MP pixel limit, EXIF orientation handling, RGBA-to-white compositing, `CKZ1` structural/CRC32/length validation, and base64-only offline wipe curtain HTML (`st.iframe`).
- Five-tab Streamlit interface (`streamlit_app.py`, `ui/`) with lazy active-tab routing, SHA-256 keyed caching, persistent `k` across color spaces, live `CKZ1` header inspector and upload decoder, and three-way rate-distortion plots.
- Standalone verification CLI (`verify_math.py`, 9 numerical checks plus `--export-figures`), unit/property/security/integration test suite (`tests/`), and ID-SAS-001 metadata (`assurance/`, `tools/project_checks.py`).
- GitHub Actions CI, static GitHub Pages report publisher (`tools/build_pages.py`), Renovate config, PR/issue templates, and project documentation.
