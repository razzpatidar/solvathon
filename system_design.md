# ChitraKala v1.0.0 - System Design

> **Project:** ChitraKala (`1.0.0`) - Matrix Image Compression Lab (SVD and 2D-DCT)
> **Event:** IIST National Mathematics Day Celebration 2026 - Math Solvathon
> **Standard:** ID-SAS-001 v0.1 Draft (internal engineering discipline; not regulatory certification)

## 1. Tech Stack (Verified Dec 2026)

| Component | Version Floor / Pin | Notes |
| --- | --- | --- |
| Python | `>=3.15` (local `3.15.2`, latest patch `3.15.3`) | Prebuilt wheels confirmed for all direct dependencies |
| uv | `0.13.10` local (latest `0.14.0`) | Manages `.venv/` and locked installs via `uv.lock` |
| NumPy | `>=2.5.5,<3` | Thin SVD, matrix math, vectorized convolutions |
| Pillow | `>=13.0.0,<14` | Safe image decoding, EXIF orientation, real JPEG baseline |
| Matplotlib | `>=3.11.2,<4` | Projector-ready figures (`layout="constrained"`) |
| Streamlit | `>=1.68.0,<2` | Local UI (`127.0.0.1`), `width="stretch"`, `st.iframe` |

Direct dependencies are declared in `pyproject.toml` and `requirements.txt`. Exact transitive versions and hashes are pinned in `uv.lock`.

## 2. Module Classification (ID-SAS-001)

| Module ID | Paths | Level | Flags | Rationale |
| --- | --- | --- | --- | --- |
| `MATH_CORE` | `math_core/__init__.py`, `types.py`, `svd_engine.py`, `codec.py`, `dct_engine.py`, `color_space.py`, `metrics.py` | `ID-AL2` | `security_sensitive`, `mutation_sensitive`, `integration_required` | Authoritative math, optimality checks, and `CKZ1` binary deserialization |
| `INPUT_BOUNDARY` | `math_core/samples.py`, `ui/wipe.py` | `ID-AL2` | `security_sensitive`, `integration_required` | Untrusted image uploads and inline comparison HTML rendered in `st.iframe` |
| `BUILD_VERIFY` | `verify_math.py`, `tools/project_checks.py`, `pyproject.toml`, `requirements.txt`, `uv.lock` | `ID-AL2` | - | Build packaging (`dist/chitrakala.zip`), dependency lock, verification checks |
| `APP_UI` | `streamlit_app.py`, `ui/__init__.py`, `ui/charts.py`, `ui/tabs/*` | `ID-AL3` | `integration_required` | Thin Streamlit orchestration, caching, lazy tab routing, plotting |
| `UI_THEME` | `ui/styles.py`, `.streamlit/config.toml` | `ID-AL4` | - | Light projector theme CSS and server defaults |

No module is classified `ID-AL1` because the app is a single-user offline loopback demo with no auth, payments, secrets, or persistent database. If exposed on a shared network or given multi-user auth, escalate the input and access boundary to `ID-AL1`.

## 3. Architecture

Strict three-layer separation: pure math and codecs in `math_core/`, thin UI in `streamlit_app.py` and `ui/`, independent verification in `tests/` and `verify_math.py`.

```mermaid
flowchart TD
    subgraph UI["Presentation (APP_UI ID-AL3 / UI_THEME ID-AL4)"]
        SB["Sidebar: Source, Resolution, Color, Presets, Exports"]
        NAV["Lazy Active-Tab Router"]
        T1["Tab 1: Live Compressor + CKZ1 Inspector"]
        T2["Tab 2: SVD Math Engine + 3-Algo Benchmark"]
        T3["Tab 3: RGB vs YCbCr"]
        T4["Tab 4: SVD vs 2D-DCT vs JPEG"]
        T5["Tab 5: Derivations & Viva"]
        WIPE["ui/wipe.py (ID-AL2: Base64 PNG Data URLs)"]
    end

    subgraph CORE["Authoritative Core (MATH_CORE / INPUT_BOUNDARY ID-AL2)"]
        SMP["samples.py (6 Samples + Hardened Upload Loader)"]
        SVD["svd_engine.py (LAPACK, CGS2 Power Iter, Randomized SVD)"]
        CKZ["codec.py (CKZ1 Binary Format + CRC32 + Bounded Zlib)"]
        CLR["color_space.py (BT.601 + Exact-Budget Allocator)"]
        DCT["dct_engine.py (8x8 DCT Matrix + Table K.1/K.2 + JPEG)"]
        MET["metrics.py (MSE, PSNR, SSIM, L_inf, Norm Check)"]
    end

    subgraph VER["Verification & CI (BUILD_VERIFY ID-AL2)"]
        CHK["tools/project_checks.py"]
        VM["verify_math.py (9 Checks + Figure Export)"]
        CI[".github/workflows/ci.yml & pages.yml"]
    end

    SB --> SMP
    SMP --> SVD & CLR & DCT
    NAV --> T1 & T2 & T3 & T4 & T5
    T1 --> WIPE & SVD & CKZ & MET
    T2 --> SVD
    T3 --> CLR & SVD & CKZ & MET
    T4 --> DCT & SVD & CKZ & MET
    CHK --> VM
    CI --> CHK
```

## 4. Key Engineering Decisions

### 4.1 Custom `CKZ1` Binary Codec (`math_core/codec.py`)
- Layout: `<4sBBHHBB` header (magic `"CKZ1"`, version `1`, color mode, height, width, channels, bit depth) + `<C*H` rank list + `<I` CRC32 of uncompressed payload + `zlib` level-9 compressed body.
- Per-channel payload uses per-vector symmetric quantization (`int8` or `int16` centered at `0` with one `float32` max-abs scale per singular vector), preserving peaked singular vectors far better than a single global min-max range.
- Decoder validates header bounds before inflating, uses bounded streaming `zlib.decompressobj().decompress(..., max_length=expected + 1)`, rejects trailing bytes and length mismatches, checks CRC32, and enforces finite/non-negative singular values and scales. Zero `pickle`, zero ZIP directory overhead.

### 4.2 SVD Algorithms (`math_core/svd_engine.py`)
- **Golub-Reinsch (`svd_fast`):** `np.linalg.svd(..., full_matrices=False)` for interactive full-image decompositions, with precomputed cumulative energy and suffix squared-singular-value sums for `O(1)` Eckart-Young lookup.
- **Two-Sided Power Iteration (`svd_power_iteration`):** Iterates `u <- A_def v`, `v <- A_def^T u` without explicitly forming `A^T A` (avoids squaring condition number `kappa(A)`), using Kahan-Parlett CGS2 double Gram-Schmidt re-orthogonalization.
- **Randomized SVD (`svd_randomized`):** Halko-Martinsson-Tropp (2011) Gaussian sketch with oversampling and stabilized subspace power iterations in `O(mn(k + p))`.
- **Auto-`k` (`solve_optimal_k`):** `O(log r)` `np.searchsorted` / exact binary search against `pack_ckz` for `max_kb`.

### 4.3 Domain Separation in Metrics (`math_core/metrics.py`)
- `compute_image_metrics` strictly compares displayed original vs displayed output (`uint8` vs `uint8`), reporting MSE, RMSE, PSNR (`+inf` when `MSE == 0`), SSIM, and `L_inf` `max_abs_err`.
- `compute_svd_norm_check` strictly compares unclipped float64 `A` vs `A_k` inside the SVD transform domain (Grayscale, RGB, or YCbCr), avoiding apples-to-oranges comparison across non-orthogonal BT.601 or `uint8` clipping.

### 4.4 DCT & Rate-Distortion (`math_core/dct_engine.py`)
- Explicit orthonormal `8x8` cosine matrix `D` with edge-replicate padding for non-multiple-of-8 images.
- Standard ISO/IEC 10918-1 Table K.1 (luminance) and Table K.2 (chrominance) quantization matrices.
- Band-grouped zigzag ordering before `zlib` compression so trailing AC zeros sit contiguously.
- Three-way rate-distortion sweep precomputes forward DCT once and compares `CKZ1 SVD`, `8x8 Block DCT (zlib)`, and real `libjpeg` (`DCT + RLE + Huffman`).

### 4.5 Streamlit State & Lazy Routing (`streamlit_app.py`)
- Horizontal radio styled as underline tabs executes only the active tab per rerun.
- `@st.cache_data` keys on image SHA-256 rather than hashing pixel arrays; sample buffers are read-only (`flags.writeable = False`).
- `image_key` tracks `sha256:max_dim` so rank `k` stays preserved when switching `RGB <-> YCbCr <-> Grayscale` on the same image, and clamps cleanly when resolution changes.

## 5. Threat Model Summary (STRIDE)

| Boundary | Threat | Mitigation | Tests |
| --- | --- | --- | --- |
| Upload -> `samples.py` | DoS / malformed file | 15 MB cap, format allowlist, 25 MP cap, `MAX_IMAGE_PIXELS` restored in `finally`, fail-closed errors | `tests/test_codec_security.py` |
| Bytes -> `unpack_ckz` | Corruption / zip bomb / NaN | Magic/version/bounds header check, bounded `decompressobj`, exact length & trailing check, CRC32, finite/sign check | `tests/test_codec_security.py` |
| App -> `ui/wipe.py` | XSS / external fetch | Server-encoded base64 PNG data URLs only, zero user text or external URLs, `st.iframe` | `tests/test_codec_security.py` |
| Browser <-> Streamlit | LAN exposure / CSRF | `.streamlit/config.toml`: `address = "127.0.0.1"`, `enableXsrfProtection = true`, `showErrorDetails = false` | `tests/test_integration.py` |
| Runtime code | Unsafe deserialization / shell | AST check in `tools/project_checks.py` forbids `pickle` imports, `allow_pickle=True`, `shell=True` | `static` check |

## 6. Requirements & Assurance Checks

16 requirement IDs are tracked in `assurance/requirements.json` and `assurance/traceability.json` (`REQ-MATH-001..008`, `REQ-CODEC-001`, `DERIVED-MATH-001`, `SEC-INPUT-001`, `SEC-CODEC-001`, `SEC-UI-001`, `REQ-UI-001`, `REQ-PERF-001`, `OPS-BUILD-001`).

Cross-platform checks in `assurance/config.json` invoke `uv run --no-sync python tools/project_checks.py <step>` so the exact same config runs on Windows locally and Ubuntu Linux in GitHub Actions:
- Configured: `build` (`dist/chitrakala.zip`), `format`, `static`, `unit` (+ `verify_math.py`), `integration` (`AppTest` + perf + config checks).
- Honestly unconfigured (`[]` / `NOT_CONFIGURED`): `coverage` (branch), `dependency`, `test_quality`, `mutation`, `fault`.

## 7. CI/CD & GitHub Pages

- **`.github/workflows/ci.yml`:** Runs on PRs and pushes to `main` using `uv sync --locked --python 3.15`, executes `tools/assurance.py run` and `check --stage pr`, and uploads `dist/chitrakala.zip` and `artifacts/assurance-runs/`.
- **`.github/workflows/pages.yml`:** Runs `verify_math.py --export-figures` and `tools/build_pages.py` to deploy a static verified mathematical report + 5 charts to GitHub Pages. *(GitHub Pages serves static files only; it cannot host a Python Streamlit backend. With GitHub Pro, private repos can publish Pages, but the published site is publicly readable unless on GitHub Enterprise Cloud.)*
- **`renovate.json`:** Weekly grouped dependency and GitHub Actions updates with `automerge: false` so human review remains mandatory.

## 8. Repository Layout

```text
.
├── .github/
│   ├── workflows/ (ci.yml, pages.yml)
│   ├── ISSUE_TEMPLATE/ (bug_report.md, feature_request.md, config.yml)
│   ├── CODEOWNERS
│   └── PULL_REQUEST_TEMPLATE.md
├── .streamlit/config.toml
├── streamlit_app.py
├── verify_math.py
├── pyproject.toml / requirements.txt / uv.lock
├── renovate.json
├── README.md / LICENSE / CHANGELOG.md / CONTRIBUTING.md / SECURITY.md / GUIDE.md / system_design.md
├── math_core/ (__init__.py, types.py, samples.py, svd_engine.py, codec.py, color_space.py, dct_engine.py, metrics.py)
├── ui/ (__init__.py, styles.py, charts.py, wipe.py, tabs/*)
├── tests/ (test_svd_math.py, test_dct_color.py, test_metrics.py, test_properties.py, test_codec_security.py, test_integration.py)
├── tools/ (assurance.py, project_checks.py, build_pages.py, pretool_policy.py)
└── assurance/ (config.json, requirements.json, traceability.json, approvals.json, waivers.json)
```
