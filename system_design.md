# System, UI & Assurance Design (v3): ChitraKala

> **Event:** IIST Math Solvathon 2026 (22 Dec 2026, 2:30 PM – 4:30 PM)
> **Stack:** Python **3.15.3** (local `3.15.2`; `.venv` via `uv` **0.14.0**) · NumPy **2.5.5** · Pillow **13.0.0** · Matplotlib **3.11.2** · Streamlit **1.68.0** (100% offline, loopback `127.0.0.1`)
> **Engineering Standard:** **ID-SAS-001 v0.1 Draft** (internal assurance discipline — *not* regulatory certification or human release approval)

### Tech Stack (Verified Latest Stable Releases — Dec 21, 2026)

| Component | Latest Stable | Release Date | Python 3.15 Status & Key API Notes |
|---|---|---|---|
| **Python** | **`3.15.3`** | Dec 8, 2026 | Local machine has `3.15.2` (`D:\python\python.exe`); compatible with all wheels below. |
| **uv** | **`0.14.0`** | Dec 17, 2026 | Content-addressed wheel caching, Windows system cert store, PEP 838 `pyvenv.cfg`. |
| **NumPy** | **`2.5.5`** | Nov 15, 2026 | Official Python 3.15 binary wheels (since `2.5.2`). Pre-release `2.6.0rc1` intentionally avoided. |
| **Pillow** | **`13.0.0`** | Oct 16, 2026 | Full Python 3.15 support + PEP 810 lazy imports (~2x faster import); requires Python ≥ 3.11; `thumbnail()` raises `ValueError` if no size fits; `ImageOps` supports `P` mode; native `os.PathLike`. |
| **Matplotlib** | **`3.11.2`** | Sep 11, 2026 | Prebuilt wheels work cleanly on Python 3.15 (supports native lazy imports). |
| **Streamlit** | **`1.68.0`** | Dec 1, 2026 | Official Python 3.15 support (since `1.66.0`, including PyArrow wheel floor); **use `width="stretch"` / `width="content"`** (replaces deprecated `use_container_width`); `st.grid` & `st.columns(..., divider=True)` available. |

> *Pin note:* `requirements.txt` specifies exact tested floors (e.g., `numpy>=2.5.5,<3`, `pillow>=13.0.0,<14`, `matplotlib>=3.11.2,<4`, `streamlit>=1.68.0,<2`); `pyproject.toml` + `uv.lock` pin exact resolved hashes for reproducible offline installs and `assurance.py fingerprint` tracking.

---

## 1. What Changed in v3 (After Adding the Assurance Kit)

1. **Workspace Finding — Leftover Metadata Detected:** The newly added `assurance/config.json`, `assurance/requirements.json`, `assurance/traceability.json`, and `tools/project_checks.py` currently belong to **`KoshKavach`** (Kotlin/Gradle/DynamoDB/AWS/Node, referencing `build/distributions/koshkavach.zip`). **None of those files will be overwritten without your confirmation** (see Section 10 decision gate).
2. **Per-Module Assurance Classification (`ID-AL2..ID-AL4`):** Formalized module boundaries separating authoritative math/codec/untrusted-input boundaries from thin UI and cosmetic CSS.
3. **Proposed Requirements & Traceability Plan:** Defined 15 testable `REQ-*` / `DERIVED-*` / `SEC-*` / `OPS-*` IDs (*proposed; human owner assignment pending*).
4. **STRIDE Threat Model & Hardened Boundaries:** Added concrete security guards for image uploads (decompression bombs, size/format caps), `.npz` deserialization (`allow_pickle=False` + bounded shapes), inline HTML/JS wipe curtain (data-URLs only, zero raw user text), and loopback-only Streamlit binding.
5. **Specialist Skill Matrix + Honest Harness Checks:** Mapped every skill in `docs/assurance/SKILL-CATALOG.md` (applicable vs N/A) and designed a real Python/`uv` `tools/project_checks.py` — leaving unconfigured checks as `[]` (`NOT_CONFIGURED`, never faked as passing) and `assurance/approvals.json` empty until real humans review.

---

## 2. Per-Module Assurance Classification (ID-SAS-001 §4)

When uncertain, the higher level is chosen. No module is downgraded because it runs behind a UI.

| Module ID | Paths | Level | Flags | Rationale |
|---|---|---|---|---|
| **`MATH_CORE`** | `math_core/types.py`, `svd_engine.py`, `dct_engine.py`, `color_space.py`, `metrics.py` | **ID-AL2** | `security_sensitive: true`, `mutation_sensitive: true`, `integration_required: true` | Authoritative math engine, Eckart–Young error verification, and `.npz` binary codec (`unpack_svd_quantized` parses untrusted compressed arrays). Incorrect math or unsafe deserialization compromises correctness or safety. |
| **`INPUT_BOUNDARY`** | `math_core/samples.py`, `ui/wipe.py` | **ID-AL2** | `security_sensitive: true`, `mutation_sensitive: false`, `integration_required: true` | Untrusted image upload parsing (decompression bomb / malformed file / EXIF / RGBA) and inline HTML/JS rendering via `st.components.v1.html` (XSS boundary). |
| **`BUILD_VERIFY`** | `tools/project_checks.py`, `verify_math.py`, `requirements.txt`, `uv.lock` | **ID-AL2** | `security_sensitive: false`, `mutation_sensitive: false`, `integration_required: false` | Build reproducibility, dependency pinning, artifact packaging (`dist/chitrakala.zip`), and verification gate execution. |
| **`APP_UI`** | `app.py`, `ui/tabs/*`, `ui/charts.py` | **ID-AL3** | `security_sensitive: false`, `mutation_sensitive: false`, `integration_required: true` | Thin orchestration, caching, lazy active-tab routing, and Matplotlib plotting. No authoritative math or file deserialization rules live here. |
| **`UI_THEME`** | `ui/styles.py`, `.streamlit/config.toml` | **ID-AL4** | `security_sensitive: false`, `mutation_sensitive: false`, `integration_required: false` | Cosmetic projector-first Academic Paper Lab styling and loopback server defaults. |

> **Why no `ID-AL1`:** Local offline single-user demo — no payments, auth/roles, secrets/TPM, or irreversible production data. **Escalation trigger:** If ever deployed onto a shared network or given auth/multi-user persistence, escalate `INPUT_BOUNDARY` + access layer to **ID-AL1**.

---

## 3. High-Level Architecture (3-Layer Separation)

Authoritative logic lives strictly in `math_core/`; UI stays thin; `tests/` and `verify_math.py` verify independently.

```mermaid
flowchart TD
    subgraph CFG["Config, Theme & Lock"]
        TOML[".streamlit/config.toml (Light Theme + 127.0.0.1)"]
        LOCK["requirements.txt + uv.lock"]
    end

    subgraph TB1["Trust Boundary: Local Browser / Untrusted Files"]
        USR["Judge / Presenter Browser"]
    end

    subgraph UI["Presentation Layer (APP_UI ID-AL3 / UI_THEME ID-AL4)"]
        SB["Sidebar (Source, max_dim, Color Mode, Presets, Exports)"]
        NAV["Lazy Active-Tab Router (Only 1 Tab Runs)"]
        T1["Tab 1: Live Compressor"]
        T2["Tab 2: SVD Math Engine"]
        T3["Tab 3: RGB vs YCbCr"]
        T4["Tab 4: SVD vs 2D-DCT"]
        T5["Tab 5: Derivations & Viva"]
        WIPE["ui/wipe.py (ID-AL2: Base64 PNG Data-URL Curtain)"]
        CH["ui/charts.py + ui/styles.py"]
    end

    subgraph CORE["Authoritative Core (MATH_CORE + INPUT_BOUNDARY ID-AL2)"]
        SMP["samples.py (Safe Loader: Size/Pixel Cap + 5 Math Samples)"]
        SVD["svd_engine.py (Two-Sided Power Iter, Fast SVD, .npz Codec)"]
        CLR["color_space.py (BT.601 Matrix + Equal-Budget Allocator)"]
        DCT["dct_engine.py (Orthonormal D, 8x8 Blocks, IJG Quant, RD)"]
        MET["metrics.py (MSE, RMSE, PSNR, Pure-NumPy SSIM, BPP)"]
        TYP["types.py (Immutable Dataclasses)"]
    end

    subgraph VER["Verification & Assurance (BUILD_VERIFY ID-AL2)"]
        CHK["tools/project_checks.py (build, format, static, unit, integration)"]
        TST["tests/ (unittest + AppTest + Property/Negative Tests)"]
        VM["verify_math.py (8 Theorem Checks + --export-figures)"]
        ASS["tools/assurance.py (schema-2 run.json + fingerprint)"]
    end

    USR -->|"Image Upload / Slider Events"| SB
    USR --> NAV
    TOML --> UI
    LOCK --> CHK
    SB --> SMP
    SMP --> SVD
    SMP --> CLR
    CLR --> SVD
    SMP --> DCT
    NAV --> T1 & T2 & T3 & T4 & T5
    T1 --> WIPE & SVD & MET
    T2 --> SVD
    T3 --> CLR & SVD & MET
    T4 --> DCT & SVD & MET
    UI --> CH
    CORE --> TYP
    CHK --> TST & VM
    ASS --> CHK
```

---

## 4. Proposed Requirements & Traceability Plan

*Status: **Proposed** — owner assignment and final review require human confirmation (no owner approval is claimed).*

| ID | Module | Proposed *Shall* Statement | Planned Code | Planned Tests |
|---|---|---|---|---|
| `REQ-MATH-001` | `MATH_CORE` | Thin SVD shall produce orthonormal factors ($U^TU=I$, $V^TV=I$), non-increasing singular values, and exact reconstruction within `1e-12` relative Frobenius error on finite matrices. | `math_core/svd_engine.py` | `tests/test_svd_math.py`, `verify_math.py` |
| `REQ-MATH-002` | `MATH_CORE` | Two-sided Power Iteration with deflation shall match reference top-$k$ singular values and rank-$k$ reconstruction within `1e-7` on well-conditioned patches without explicitly forming $A^TA$, and shall record convergence residuals per mode. | `math_core/svd_engine.py` | `tests/test_svd_math.py`, `verify_math.py` |
| `REQ-MATH-003` | `MATH_CORE` | Truncated rank-$k$ raw reconstruction error shall match Eckart–Young–Mirsky ($\|A-A_k\|_F = \sqrt{\sum_{i>k}\sigma_i^2}$, $\|A-A_k\|_2 = \sigma_{k+1}$) within `1e-10` and shall not exceed any random orthonormal rank-$k$ projection. | `math_core/svd_engine.py` | `tests/test_svd_math.py`, `tests/test_properties.py` |
| `REQ-MATH-004` | `MATH_CORE` | Break-even threshold shall use exact integer arithmetic `k_save_max = (m*n - 1) // (m + n + 1)` such that parameter CR is strictly `> 1` for `k <= k_save_max` and `<= 1` otherwise; storage reports shall expose both parameter count and real serialized bytes. | `math_core/svd_engine.py` | `tests/test_svd_math.py`, `tests/test_properties.py` |
| `REQ-MATH-005` | `MATH_CORE` | The $8\times 8$ DCT matrix $D$ shall satisfy $\|D^TD - I\|_\infty < 10^{-12}$; block DCT with edge-replicate padding shall handle non-multiple-of-8 dimensions and invert accurately (`< 1e-12` unquantized). | `math_core/dct_engine.py` | `tests/test_dct_color.py`, `verify_math.py` |
| `REQ-MATH-006` | `MATH_CORE` | Full-range BT.601 RGB↔YCbCr transforms shall round-trip within `1e-10`, and equal-budget rank allocation shall preserve `k_Y + k_Cb + k_Cr == total_k_sum` with every channel clamped in `[1, max_rank]`. | `math_core/color_space.py` | `tests/test_dct_color.py`, `tests/test_properties.py` |
| `REQ-MATH-007` | `MATH_CORE` | Pure-NumPy metrics shall return `PSNR = inf` when `MSE == 0`, handle images smaller than the default SSIM window (`11×11`), and produce bounded finite SSIM values for constant and identical images (`1.0`). | `math_core/metrics.py` | `tests/test_metrics.py`, `tests/test_properties.py` |
| `REQ-CODEC-001` | `MATH_CORE` | Quantized `uint8`/`int16` `.npz` packing and unpacking shall round-trip shapes, finite values, and honest compressed byte counts / BPP. | `math_core/svd_engine.py` | `tests/test_codec_security.py`, `tests/test_integration.py` |
| `DERIVED-MATH-001` | `MATH_CORE` | Zero/constant matrices ($\sigma_1 = 0$), `1×1` edge cases, and clipping perturbations shall never emit `NaN`, `ZeroDivisionError`, or hide the raw-vs-clipped Eckart–Young gap. | `svd_engine.py`, `metrics.py` | `tests/test_properties.py` |
| `SEC-INPUT-001` | `INPUT_BOUNDARY` | Image upload loader shall enforce max upload bytes (`15 MB`), format allowlist (`PNG`, `JPEG`, `BMP`, `WEBP`), pre-decode dimension & pixel cap (`Image.MAX_IMAGE_PIXELS = 25_000_000`), EXIF transpose, RGBA→RGB white compositing, and fail closed with user-safe error messages (no tracebacks/paths). | `math_core/samples.py` | `tests/test_codec_security.py` |
| `SEC-CODEC-001` | `MATH_CORE` | `.npz` unpacking shall invoke `np.load(..., allow_pickle=False)`, enforce max archive/uncompressed bytes, validate expected keys, dtypes, finite scalars, channel counts (`1` or `3`), and bounded dimensions (`1..2048`), rejecting malformed archives before allocation/reconstruction. | `math_core/svd_engine.py` | `tests/test_codec_security.py` |
| `SEC-UI-001` | `INPUT_BOUNDARY` | Inline Wipe Curtain HTML/JS shall embed only server-generated base64 PNG data URLs, interpolate zero unescaped filenames or user text, make zero external network requests, and run under loopback binding (`127.0.0.1`) with Streamlit XSRF protection enabled. | `ui/wipe.py`, `.streamlit/config.toml` | `tests/test_codec_security.py`, `tests/test_integration.py` |
| `REQ-UI-001` | `APP_UI` | UI shall route lazily so only the active tab executes per rerun, key `@st.cache_data` by image SHA-256 (not raw array hashing), and clamp `k` into `[1, max_rank]` whenever image/resolution changes. | `app.py`, `ui/tabs/*` | `tests/test_integration.py` (Streamlit `AppTest`) |
| `REQ-PERF-001` | `APP_UI` | Benchmark script/test shall measure `320×320` thin SVD, cached slider matmul, and RD sweep using fixed synthetic workloads with warmup and repeated samples, without claiming portable wall-clock guarantees. | `tests/test_integration.py` | `tests/test_integration.py` |
| `OPS-BUILD-001` | `BUILD_VERIFY` | `tools/project_checks.py` shall run real subprocess checks (no shell expansion, no swallowed errors) and produce a reproducible `dist/chitrakala.zip` matching `build_artifacts`; unconfigured tools remain `[]` (`NOT_CONFIGURED`). | `tools/project_checks.py`, `assurance/config.json` | `verify_math.py`, `assurance.py run` |

---

## 5. Threat & Failure Model (STRIDE Summary)

| Boundary | Threat (STRIDE) | Failure / Attack Scenario | Mitigation | Verification |
|---|---|---|---|---|
| Upload → `samples.py` | **DoS / Tampering** | Decompression bomb (small PNG expanding to 200 MP), oversized file, spoofed extension, corrupt bytes | `15 MB` raw cap, `Image.MAX_IMAGE_PIXELS` + header size check before `load()`, format allowlist on `Image.format`, fail-closed clean error | `tests/test_codec_security.py` (synthetic bomb/truncated/text-as-PNG) |
| `.npz` bytes → `unpack_svd_quantized` | **Tampering / RCE / DoS** | Pickle gadget in crafted `.npz` (`allow_pickle=True`), zip bomb, `NaN`/`Inf` scales, huge claimed `(m, n)` | `allow_pickle=False`, strict key allowlist, bounded uncompressed byte read, `m, n <= 2048`, `k <= min(m, n)`, finite check | `tests/test_codec_security.py` (malformed/pickle/zip-ratio/NaN `.npz`) |
| App → `ui/wipe.py` HTML/JS | **Spoofing / XSS / Disclosure** | Malicious filename (`<script>...`) injected into HTML component; external CDN leakage | Zero filenames or user strings passed into `wipe.py`; only Pillow-encoded base64 PNG strings + integer width/height; zero external URLs | `tests/test_codec_security.py` (inspect HTML output) |
| Browser ↔ Streamlit Server | **Elevation / CSRF** | Unintended LAN exposure or disabled XSRF | `.streamlit/config.toml` sets `address = "127.0.0.1"`, `enableXsrfProtection = true`, `headless = true` (explicit local-only demo) | Config inspection + startup doc check |
| `math_core` numerical stability | **Integrity** | Degenerate $\sigma_i \approx \sigma_{i+1}$, constant image (`σ_1 = 0`), clipping error masking theorem | Two-sided Power Iteration (`Aᵀ(Av)`), Gram–Schmidt re-orthogonalization, zero guards, display both **Raw Float64** and **Clipped `uint8`** error | `verify_math.py` + `tests/test_properties.py` |
| Supply chain / `uv.lock` | **Tampering** | Unpinned transitive packages, stale versions, unverified wheel sources | Minimal 4 direct deps (`numpy==2.5.5`, `pillow==13.0.0`, `matplotlib==3.11.2`, `streamlit==1.68.0`), isolated `.venv` (Python `3.15.x`), committed `pyproject.toml` + `uv.lock` | `assurance.py fingerprint` (hashes manifest/lock) |

*Note on residual risk:* If a judge runs the server on open campus Wi-Fi overriding `--server.address 0.0.0.0`, Streamlit exposes an unauthenticated local demo. Keep bound to `127.0.0.1` on the presenting laptop only.

---

## 6. Specialist Skill Applicability (`docs/assurance/SKILL-CATALOG.md`)

| Skill | Applicable? | Role in ChitraKala |
|---|---|---|
| `assurance-plan` | **Yes** | Produced this v3 module classification, requirement plan, and decision gate. |
| `assurance-threat-model` | **Yes** | STRIDE table above (upload, `.npz`, wipe HTML/JS, loopback boundary). |
| `assurance-web-security` | **Yes** | Upload restrictions, HTML/XSS hygiene in `ui/wipe.py`, Streamlit XSRF/loopback. |
| `assurance-property-testing` | **Yes** | Deterministic-seed property tests for invariants (orthogonality, monotonic $E(k)$, round-trips, odd/1×1/constant images). |
| `assurance-test-quality` | **Yes** | Ensures tests assert quantitative tolerances and negative/malformed cases — no empty assertions or copy-pasted math formulas. |
| `assurance-evidence-integrity` | **Yes** | Exact `dist/chitrakala.zip` `build_artifacts`, schema-2 `run.json`, scope fingerprint matching `uv.lock` + configs. |
| `assurance-supply-chain` | **Yes** | Minimal 4-package surface, pinned `uv.lock`; `checks.dependency` stays `[]` unless `pip-audit`/`osv-scanner` is installed. |
| `assurance-performance` | **Yes** | Warmup + repeated timing measurements for `320×320` SVD, slider matmul, RD sweep (`REQ-PERF-001`). |
| `assurance-language-review` | N/A | Profiles cover Java/Kotlin/C++/Rust/Go; this project is pure Python/NumPy. |
| `assurance-concurrency` | N/A | Single-user local Streamlit demo with immutable read-only `@st.cache_data` results (no shared DB/Redis/workers). |
| `assurance-database-integrity` | N/A | No database, persistence layer, or migrations. |
| `assurance-cryptography` | N/A | No encryption, secrets, keys, TPM, or tokens. |
| `assurance-api-contracts` | N/A | No external REST/gRPC/Protobuf/Redis API contracts. |
| `assurance-fault-injection` | N/A | No external network/cloud dependencies (corrupt-file tests live in `tests/test_codec_security.py`). |
| `assurance-operational-recovery` | N/A | Stateless local demo; rollback = `git revert` or restore prior `dist/chitrakala.zip`. |
| `assurance-minecraft-platform` | N/A | Not a Minecraft plugin/proxy. |

---

## 7. Mathematical Core & Repository Layout

```text
c:\Users\sunmi\Documents\solvathon\
├── .streamlit/config.toml      # Light Academic theme + address=127.0.0.1 + XSRF enabled
├── app.py                      # Thin entry point (~150 lines): state, caching, sidebar, router
├── verify_math.py              # CLI proof of 8 theorems + optional --export-figures
├── pyproject.toml              # Project metadata + direct deps (Python >=3.15, latest floors)
├── requirements.txt            # Exported exact/bounded direct deps: numpy, pillow, matplotlib, streamlit
├── uv.lock                     # Pinned transitive versions & wheel hashes (fingerprinted)
├── GUIDE.md                    # Derivations, complexity, 5-min demo script, viva Q&A
├── math_core/
│   ├── __init__.py
│   ├── types.py                # SVDResult, PowerIterResult, QualityMetrics, StorageReport, DCTResult
│   ├── samples.py              # 5 deterministic math samples + hardened upload loader
│   ├── svd_engine.py           # Two-sided Power Iter, fast SVD, Eckart-Young, auto-k, safe .npz codec
│   ├── color_space.py          # Explicit BT.601 matrix + exact-budget YCbCr allocator
│   ├── dct_engine.py           # Explicit 8x8 DCT matrix D, vectorized blocks, IJG quant, RD sweep
│   └── metrics.py              # MSE, RMSE, PSNR, pure-NumPy Gaussian SSIM, residual map, BPP
├── ui/
│   ├── __init__.py
│   ├── styles.py               # CSS cards, pills, active tab bar, tabular numerals
│   ├── charts.py               # Projector-ready Matplotlib plots (indigo/teal/magma)
│   ├── wipe.py                 # Safe offline HTML/JS before-after drag curtain (data-URLs only)
│   └── tabs/                   # compressor.py, svd_engine_tab.py, color_tab.py, dct_tab.py, viva_tab.py
├── tests/
│   ├── test_svd_math.py        # REQ-MATH-001..004
│   ├── test_dct_color.py       # REQ-MATH-005..006
│   ├── test_metrics.py         # REQ-MATH-007
│   ├── test_properties.py      # DERIVED-MATH-001 + invariant sweeps
│   ├── test_codec_security.py  # REQ-CODEC-001, SEC-INPUT-001, SEC-CODEC-001, SEC-UI-001
│   └── test_integration.py     # REQ-UI-001, REQ-PERF-001 (Streamlit AppTest + benchmark)
└── tools/project_checks.py     # Replaced ONLY after user confirms migrating off KoshKavach
```

---

## 8. UI/UX Design System ("Academic Paper Lab") & Wireframes

### 8.1 Visual Tokens & Projector Hygiene
- **Theme:** `.streamlit/config.toml` sets light base (`#F8FAFC` canvas, `#FFFFFF` cards with `1px solid #E2E8F0`, `#F1F5F9` sidebar, `#0F172A` text).
- **Colorblind-safe chart pair:** Indigo `#3730A3` (SVD) · Teal `#0F766E` (DCT) · Crimson `#E11D48` (active `k` cursor / `EXPANDING` banner) · Emerald `#15803D` (`COMPRESSING` / `VERIFIED`) · `magma` (residual heatmap `|A - A_k|`).
- **Typography & Sizing API:** Offline system sans (`'Segoe UI', system-ui, sans-serif`) + tabular monospace (`'Cascadia Mono', Consolas, monospace`, `tabular-nums`) for jitter-free KPI digits; `14px+` body, `22–26px` KPI values, `12pt` chart ticks, `2.2px` plot strokes. On Streamlit `1.68.0`, use `width="stretch"` / `width="content"` everywhere (never deprecated `use_container_width`) and leverage `st.columns(..., divider=True)` where helpful.

### 8.2 State, Caching & Lazy Routing Flow
```mermaid
sequenceDiagram
    participant J as Judge / Presenter
    participant S as app.py (Lazy Router)
    participant SS as st.session_state
    participant CD as @st.cache_data (sha256-keyed)
    participant M as math_core (ID-AL2)

    J->>S: Upload photo or select sample
    S->>M: safe_load_image(bytes, max_dim) [size/pixel/format checks]
    M-->>S: ImageBundle (or fail-closed user-safe error)
    S->>SS: image_key changed -> clamp k into [1, max_rank], clear pi_result
    S->>CD: decompose(sha256, max_dim, color_mode, _rgb)
    CD-->>S: Cached tuple[SVDResult, ...]

    J->>S: Drag rank slider k = 30
    S->>SS: Update SS["k"] = 30 (only active tab renders)
    S->>M: reconstruct_rank_k(svd, 30) + compute_metrics()
    M-->>S: Raw float64 + Clipped uint8 + QualityMetrics + StorageReport
    S-->>J: Redraw KPI cards + 3-Up Grid or Wipe Curtain
```

### 8.3 Persistent Shell & Tab Wireframes
```text
┌─────────────────┬──────────────────────────────────────────────────────────────────┐
│ SIDEBAR         │ ChitraKala  ·  Matrix Image Compression Lab (SVD & 2D-DCT)       │
│ Source / Upload │ [320×320] [RGB] [Max Rank r=320] [Break-even k_save_max=159]     │
│ Working Res     ├──────────────────────────────────────────────────────────────────┤
│ Color Mode      │ Live Compressor | SVD Engine | RGB vs YCbCr | SVD vs DCT | Viva  │
│ Presets         ├──────────────────────────────────────────────────────────────────┤
│  [k=5] [95% E]  │                     ACTIVE TAB ONLY                              │
│  [k_max] [Reset]│              (Lazy routing: fast slider drag)                    │
│ Exports         │                                                                  │
│  [.npz] [.png]  │                                                                  │
└─────────────────┴──────────────────────────────────────────────────────────────────┘
```

| Tab | Demo Beat (~1 min each) | Key Controls & Visuals |
|---|---|---|
| **1. Live Compressor** | Hook | KPI strip (Param CR, Real `.npz` Bytes & BPP, PSNR, SSIM, Energy %) · rank `k` slider + Auto-`k` optimizer · `3-Up Grid` (Original \| Compressed \| Amplified `|A-A_k|` heatmap) or drag **`Wipe Curtain`** · crimson warning banner when `k > k_save_max`. |
| **2. SVD Math Engine** | Proof | Linear/Log scree plot + cumulative energy cursor · Rank-1 outer-product explorer ($\sigma_i u_i v_i^T$ vs $A_i$) · **Eckart–Young Table** (theory vs raw vs clipped vs random rank-`k` baseline) · **Live Two-Sided Power Iteration** (`2×2` textbook or `16×16` crop, convergence plot + diff vs `np.linalg.svd`). |
| **3. RGB vs YCbCr** | Human Vision | Equal total rank budget ($k_Y + k_{Cb} + k_{Cr} = 3k$) · luminance share slider (`33%..80%`) · side-by-side comparison + `Δ PSNR / Δ SSIM` pills + 3-channel $\sigma_i$ decay chart. |
| **4. SVD vs 2D-DCT** | Modern Tech | Matched real BPP/quality comparison · **Rate–Distortion curves** (PSNR/SSIM vs BPP) · **64 `8×8` DCT basis tiles + `D` heatmap** · 4-row trade-off table (*Why JPEG uses DCT instead of SVD*). |
| **5. Derivations & Viva** | Reference | LaTeX derivations, Big-O table, real-byte caveat, expandable judge Q&A cards, citations. |

---

## 9. Assurance Checks Mapping (`tools/project_checks.py` for Python + `uv`)

`checks` commands are subprocess argv lists (no shell strings). Uninstalled tools remain `[]` (**`NOT_CONFIGURED`**, never falsely green):

| Check Key | Proposed Command | Real Behavior |
|---|---|---|
| `build` | `[".venv\\Scripts\\python.exe", "tools/project_checks.py", "build"]` | Writes deterministic `dist/chitrakala.zip` (excludes `.venv/`, caches, logs) — matches `build_artifacts: ["dist/chitrakala.zip"]`. |
| `format` | `[..., "tools/project_checks.py", "format"]` | Trailing-whitespace & final-newline check across `math_core/`, `ui/`, `tests/`, `app.py`, `verify_math.py`, `tools/project_checks.py`. |
| `static` | `[..., "tools/project_checks.py", "static"]` | `python -m compileall -q` + verifies zero `allow_pickle=True` or `shell=True` calls in project source. |
| `unit` | `[..., "tools/project_checks.py", "unit"]` | `unittest discover -s tests -p "test_*.py" -v` (excluding integration tag if split) + `verify_math.py` (8 theorem checks). |
| `integration` | `[..., "tools/project_checks.py", "integration"]` | `unittest` running end-to-end upload→SVD→pack→unpack + Streamlit `AppTest` smoke test across all 5 tabs + perf baseline (`REQ-PERF-001`). |
| `coverage` | `[]` | **`NOT_CONFIGURED`** (branch coverage requires installing & enforcing e.g. `coverage.py --branch`). |
| `dependency` | `[]` | **`NOT_CONFIGURED`** (requires installing `pip-audit` or `osv-scanner`). |
| `test_quality` | `[]` | **`NOT_CONFIGURED`** (manual assertion audit performed during review; no fake pass script). |
| `mutation` | `[]` | **`NOT_CONFIGURED`** (requires `mutmut` if desired). |
| `fault` | `[]` | **`NOT_CONFIGURED`** (corrupt/oversized input tests live under `unit`/`integration`). |

> **Human approvals & release gate note:** `assurance/approvals.json` remains `[]`. After running `assurance.py run` and `assurance.py check --stage pr --run <RUN>`, any `release` gate stays **BLOCKED** until real human reviewers sign off with the current `assurance.py fingerprint` — AI review does **not** count as human approval under ID-SAS-001. Note also `tools/assurance.py` expects Git-tracked state for clean provenance; we'll check if this folder is a Git repo before running release checks.

---

## 10. Decisions Required Before Implementation

1. **Leftover KoshKavach Assurance Files:** Already cleared and reset to unconfigured fail-closed scaffolds; confirm configuring `assurance/` + `tools/project_checks.py` for **ChitraKala**.
2. **Environment:** Confirm creating `.venv/` via `uv` (`0.14.0`) using **Python `3.15.x`** (local `3.15.2`, or upgrade to `3.15.3` first if desired) with `numpy 2.5.5`, `pillow 13.0.0`, `matplotlib 3.11.2`, `streamlit 1.68.0` (generating `pyproject.toml`, `uv.lock`, and `requirements.txt`).
3. **Optional Tooling:** Want me to also install `coverage` (branch coverage) or `pip-audit` in `.venv`, or keep the install minimal (4 packages only) and leave those checks honestly `NOT_CONFIGURED`?
4. **Custom Image:** Any local image (e.g., IIST logo) to bundle alongside the 5 procedural math samples?
