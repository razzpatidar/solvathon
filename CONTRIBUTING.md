# Contributing

Thank you for helping improve ChitraKala.

## Local Setup

Requirements: Python 3.15+ and `uv`.

```powershell
uv sync --locked --python 3.15
```

Launch the app locally:

```powershell
uv run --no-sync streamlit run streamlit_app.py
```

## Before Opening a Pull Request

1. Keep mathematical logic in `math_core/` and UI orchestration in `streamlit_app.py` / `ui/`. Do not put numerical algorithms inside Streamlit callbacks.
2. Run all local verification checks:

```powershell
uv run --no-sync python tools/project_checks.py format
uv run --no-sync python tools/project_checks.py static
uv run --no-sync python tools/project_checks.py unit
uv run --no-sync python tools/project_checks.py integration
```

3. For changes to `ID-AL2` modules (`math_core/`, `ui/wipe.py`, `verify_math.py`, `tools/project_checks.py`), update `assurance/requirements.json` and `assurance/traceability.json` when behavior changes, reference requirement IDs in tests, and run:

```powershell
uv run --no-sync python tools/assurance.py run
uv run --no-sync python tools/assurance.py check --stage pr --run <RUN_PATH>
```

4. Do not commit secrets, generated `.ckz`/`.npz` exports, `dist/`, or `artifacts/`.
5. Automated checks and AI reviews do not replace human review. All changes to `main` should go through a pull request with human review.
6. Update `CHANGELOG.md` under `[Unreleased]` for user-visible changes.

## Style & Safety Rules

- Match existing Python type annotations (`from __future__ import annotations`, frozen `slots=True` dataclasses).
- Never introduce `pickle`, `allow_pickle=True`, or `shell=True` in runtime code.
- Never interpolate filenames or user-supplied strings directly into HTML or JavaScript.
- Keep comments focused on non-obvious invariants or numerical/security reasons.
