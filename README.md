# ChitraKala

Version `1.0.0`

ChitraKala is an offline Python and Streamlit application for image compression using matrix mathematics, built for the IIST National Mathematics Day Celebration 2026 (Math Solvathon).

It combines exact and approximate SVD algorithms, a custom binary codec (`CKZ1`), BT.601 color-space bit allocation, an explicit `8x8` 2D-DCT encoder, and a real `libjpeg` baseline so every formula can be inspected and measured against actual byte sizes.

## Features

- **Live Compressor:** Interactive rank-`k` truncation, Auto-`k` binary search (target energy, PSNR, parameter ratio, or exact KB budget), 3-up view (original, compressed, amplified max-channel error map), and an offline drag wipe curtain rendered through `st.iframe`.
- **`CKZ1` Binary Codec (`math_core/codec.py`):** Per-vector symmetric `int8`/`int16` quantization with a fixed struct header, CRC32 checksum, and bounded streaming `zlib` decompression. Includes a live header inspector and `.ckz` upload decoder.
- **SVD Algorithms (`math_core/svd_engine.py`):**
  - Thin SVD via LAPACK Golub-Reinsch (`np.linalg.svd`).
  - Two-sided Power Iteration with Kahan-Parlett CGS2 double Gram-Schmidt re-orthogonalization.
  - Randomized truncated SVD (Halko-Martinsson-Tropp 2011) with oversampling and subspace power iterations.
  - Eckart-Young-Mirsky verification table against random orthonormal rank-`k` projections.
- **Color Space Lab (`math_core/color_space.py`):** Full-range BT.601 RGB-to-YCbCr conversion with equal-budget rank allocation (`k_Y + k_Cb + k_Cr = 3k`) and real `CKZ1` byte comparisons.
- **DCT and JPEG Benchmark (`math_core/dct_engine.py`):** Explicit orthonormal `8x8` DCT matrix, ISO/IEC 10918-1 Table K.1/K.2 quantization matrices, band-grouped zigzag `zlib` compression, and a three-curve rate-distortion plot (`CKZ1 SVD`, `Block 2D-DCT`, and real `libjpeg`).
- **Offline Samples (`math_core/samples.py`):** `Synthetic Landscape`, `Geometric Emblem`, `Typography & Grid`, `Checkerboard & Stripes`, `Zone Plate Chart`, and `White Noise Control`, plus hardened image uploads.

## Quick Start

Requires Python `3.15+` and [`uv`](https://docs.astral.sh/uv/).

```powershell
uv sync --locked --python 3.15
uv run --no-sync streamlit run app.py
```

The app binds locally to `http://127.0.0.1:8501` with XSRF protection enabled.

## Verification

```powershell
# Standalone theorem verifier (9 checks)
uv run --no-sync python verify_math.py

# Export 5 backup PNG figures to figures_out/
uv run --no-sync python verify_math.py --export-figures

# Project checks (format, AST safety + compileall, unit, integration, build)
uv run --no-sync python tools/project_checks.py format
uv run --no-sync python tools/project_checks.py static
uv run --no-sync python tools/project_checks.py unit
uv run --no-sync python tools/project_checks.py integration
uv run --no-sync python tools/project_checks.py build

# Full ID-SAS-001 harness run + PR gate
uv run --no-sync python tools/assurance.py run
uv run --no-sync python tools/assurance.py check --stage pr --run <RUN_PATH>
```

Latest measured local output (`verify_math.py`, Python 3.15.2 / NumPy 2.5.5):
- `sigma_err = 8.88e-16` (2x2 exact matrix)
- `cgs2_orth = 3.33e-16` (two-sided Power Iteration with CGS2)
- `err/opt = 1.000751` (Randomized SVD vs Eckart-Young optimum on `Geometric Emblem`, 128x128, `k=16`)
- `max_frob_gap = 1.82e-12` (Eckart-Young equality)
- `real_CR = 5.41x` (`CKZ1` int8, `128x128 RGB`, `k=12`)

## GitHub Pages Note

GitHub Pages serves static files only and cannot run a Python Streamlit backend. `.github/workflows/pages.yml` builds and publishes a static verification report (`site/index.html`) containing the live theorem-check output and exported charts using `tools/build_pages.py`.

On **GitHub Pro**, Pages can be published from a **private repository**, though the published site itself is publicly accessible to anyone with the URL (private site access control requires GitHub Enterprise Cloud).

## Project Docs

- [system_design.md](system_design.md) - architecture, module levels, codec layout, threat model
- [GUIDE.md](GUIDE.md) - 5-minute demo script, formulas, hand-worked 2x2 SVD, references
- [CONTRIBUTING.md](CONTRIBUTING.md) - setup, checks, and PR rules
- [SECURITY.md](SECURITY.md) - threat boundaries and vulnerability reporting
- [CHANGELOG.md](CHANGELOG.md) - release history
- [docs/assurance/HARNESS-README.md](docs/assurance/HARNESS-README.md) - ID-SAS-001 harness reference

## Authors

- **Raj Patidar** (`@razzpatidar`) - architecture, `CKZ1` codec, security boundaries, UI, CI/CD
- **Mradul Satsangi** (`@mradulsatsangi`) - mathematical fundamentals (SVD, Eckart-Young, 2D-DCT, BT.601)

## License

MIT License. See [LICENSE](LICENSE).
