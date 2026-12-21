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
uv run --no-sync streamlit run streamlit_app.py
```

The app binds locally to `http://127.0.0.1:8501` with XSRF protection enabled.

## How to Use

1. Open the app (locally at `http://127.0.0.1:8501` or via your deployed Streamlit URL).
2. In the left sidebar under **Input Image**:
   - Choose **Built-in Sample** to pick one of the 6 test images (`Synthetic Landscape`, `Geometric Emblem`, `Typography & Grid`, `Checkerboard & Stripes`, `Zone Plate Chart`, `White Noise Control`).
   - Or choose **Upload Image** and upload a `PNG`, `JPEG`, `BMP`, or `WEBP` file (up to 15 MB, 25 MP cap).
   - Pick a **Working resolution** (`128` to `512` px; `320` px is the default for responsive sliders) and a **Color space** (`RGB`, `YCbCr`, or `Grayscale`).
3. Use the 5 tabs across the top:
   - **Live Compressor:** Drag the **Rank k** slider, toggle **Wipe Curtain** to drag the before/after split, expand **Auto-k optimizer** to solve for a target energy, PSNR, parameter ratio, or exact `.ckz` KB budget, and switch **Storage / decode mode** to compare `int8`/`int16` `.ckz` against raw float sizes. Expand **CKZ1 Binary Container Inspector & Live File Decoder** to inspect the header/CRC32 or re-upload a downloaded `.ckz` file to decode it back.
   - **SVD Math Engine:** Inspect singular-value decay, step through single rank-1 layers and the first 5 cumulative thumbnails, verify the Eckart-Young table against random rank-`k` baselines, and click **Run 3-Way Benchmark** to compare Golub-Reinsch, two-sided Power Iteration (CGS2), and Randomized SVD.
   - **RGB vs YCbCr:** Keep total rank budget fixed (`K = 3k`) and drag luminance share from `33%` to `80%` to compare PSNR, SSIM, and actual `CKZ1` bytes.
   - **SVD vs 2D-DCT:** Pick a quality tier to compare `CKZ1 SVD`, `8x8 Block DCT` (band-grouped zigzag `zlib`), and real `libjpeg` side by side alongside the 3-curve rate-distortion plot and 64 DCT basis tiles.
   - **Derivations & Viva:** Reference equations, complexity table, and common Q&A.
4. Use sidebar **Quick Presets** (`k = 5`, `95% Energy`, `k_max`, `Reset`) and **Exports** to download the current `.ckz` file or reconstructed `.png`.

## Deployment

### Streamlit Community Cloud (Primary)

1. Open https://share.streamlit.io and sign in with GitHub.
2. Click **Create app**, select repository `<github-username>/<repo-name>`, branch `main`, and main file `streamlit_app.py`.
3. Open **Advanced settings** and set **Python version** to **`3.15`** (the default is `3.12`).
4. Click **Deploy**. Packages are installed from `requirements.txt`, and pushes to `main` redeploy automatically.

Once deployed, you will have two separate URLs:
- Live interactive app: `https://<your-app>.streamlit.app`
- Static CI verification report (GitHub Pages): `https://<github-username>.github.io/<repo-name>/`

### Docker (Backup / PaaS)

`Dockerfile` uses a multi-stage `python:3.15-slim` image with `uv 0.13.10`, locked installs from `uv.lock`, a non-root user (`appuser`), and a healthcheck against `/_stcore/health`.

```powershell
# Build image
docker build -t chitrakala:1.0.0 .

# Run locally on port 8501
docker run --rm -p 8501:8501 chitrakala:1.0.0

# Optional custom port (matches PaaS hosts that inject PORT)
docker run --rm -e PORT=8080 -p 8080:8080 chitrakala:1.0.0
```

Open `http://127.0.0.1:8501` (or your mapped host port). The container overrides the `127.0.0.1` loopback bind from `.streamlit/config.toml` with `0.0.0.0` at startup so container networking and platform health checks work cleanly.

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

## Repository Layout

```text
.
|-- .github/workflows/       ci.yml (tests & PR gate), pages.yml (static report)
|-- .streamlit/config.toml   light theme, loopback bind, XSRF enabled
|-- math_core/               SVD, CKZ1 codec, DCT, BT.601, metrics, samples
|-- ui/                      styles, charts, offline wipe curtain, 5 tabs
|-- tests/                   unit, property, security, and AppTest integration tests
|-- tools/                   assurance harness, project checks, Pages builder
|-- assurance/               ID-SAS-001 config, requirements, traceability
|-- streamlit_app.py         main Streamlit entrypoint
|-- verify_math.py           standalone 9-check theorem verifier
|-- Dockerfile               multi-stage container backup (non-root)
|-- renovate.json            dependency and GitHub Actions update config
`-- pyproject.toml / uv.lock / requirements.txt
```

## Project Docs

- [system_design.md](system_design.md) - architecture, module levels, codec layout, threat model
- [GUIDE.md](GUIDE.md) - 5-minute demo script, formulas, hand-worked 2x2 SVD, references
- [CONTRIBUTING.md](CONTRIBUTING.md) - setup, checks, and PR rules
- [SECURITY.md](SECURITY.md) - threat boundaries and vulnerability reporting
- [CHANGELOG.md](CHANGELOG.md) - release history
- [docs/assurance/HARNESS-README.md](docs/assurance/HARNESS-README.md) - ID-SAS-001 harness reference

## Authors

- **<Author 1>** (`@<github-username>`) - architecture, `CKZ1` codec, security boundaries, UI, CI/CD
- **<Author 2>** (`@<collaborator-username>`) - mathematical fundamentals (SVD, Eckart-Young, 2D-DCT, BT.601)

## License

MIT License. See [LICENSE](LICENSE).
