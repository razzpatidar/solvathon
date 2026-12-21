#!/usr/bin/env python3
"""Real project verification checks for ChitraKala (ID-SAS-001 harness).

Runs subprocess argv directly with no shell expansion and no swallowed errors.
"""
from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUNTIME_FILES_ROOTS = ("math_core", "ui")
RUNTIME_SINGLETONS = ("streamlit_app.py", "verify_math.py")
DIST_PATH = ROOT / "dist" / "chitrakala.zip"


def _run(*args: str) -> None:
    print("+ " + " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def _iter_py_files(include_tests: bool = True, include_tools: bool = True) -> list[Path]:
    files: list[Path] = []
    for name in RUNTIME_SINGLETONS:
        p = ROOT / name
        if p.is_file():
            files.append(p)
    roots = list(RUNTIME_FILES_ROOTS)
    if include_tests:
        roots.append("tests")
    if include_tools:
        roots.append("tools")
    for base in roots:
        d = ROOT / base
        if d.is_dir():
            files.extend(sorted(d.rglob("*.py")))
    return sorted(set(files))


def _check_build() -> None:
    DIST_PATH.parent.mkdir(parents=True, exist_ok=True)
    include_paths: list[Path] = []
    for name in (
        "streamlit_app.py",
        "verify_math.py",
        "pyproject.toml",
        "requirements.txt",
        "uv.lock",
        "README.md",
        "LICENSE",
        "CHANGELOG.md",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "GUIDE.md",
        "system_design.md",
        ".streamlit/config.toml",
    ):
        p = ROOT / name
        if p.is_file():
            include_paths.append(p)
    for base in ("math_core", "ui"):
        d = ROOT / base
        if d.is_dir():
            include_paths.extend(sorted(p for p in d.rglob("*.py") if "__pycache__" not in p.parts))

    if not include_paths:
        raise SystemExit("No files found to bundle")

    with zipfile.ZipFile(DIST_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(set(include_paths)):
            rel = path.relative_to(ROOT).as_posix()
            info = zipfile.ZipInfo(rel, date_time=(2026, 12, 21, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, path.read_bytes())

    print(f"Built {DIST_PATH.relative_to(ROOT).as_posix()} ({DIST_PATH.stat().st_size} bytes, {len(include_paths)} files)")


def _check_format() -> None:
    files = _iter_py_files(include_tests=True, include_tools=True)
    problems: list[str] = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if text and not text.endswith("\n"):
            problems.append(f"{path.relative_to(ROOT).as_posix()}: missing final newline")
        for idx, line in enumerate(text.splitlines(), 1):
            if line.rstrip() != line:
                problems.append(f"{path.relative_to(ROOT).as_posix()}:{idx}: trailing whitespace")
    if problems:
        raise SystemExit("\n".join(problems))
    print(f"Whitespace & EOF newline check passed in {len(files)} Python files (no ruff/black configured).")


def _check_static() -> None:
    py_exe = sys.executable
    _run(py_exe, "-m", "compileall", "-q", "math_core", "ui", "tests", "tools", "streamlit_app.py", "verify_math.py")

    # AST security check on runtime source: forbid allow_pickle=True and shell=True.
    runtime_files = _iter_py_files(include_tests=False, include_tools=False)
    violations: list[str] = []
    for path in runtime_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import) and any(a.name.split(".")[0] == "pickle" for a in node.names):
                violations.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}: forbidden pickle import")
            elif isinstance(node, ast.ImportFrom) and (node.module or "").split(".")[0] == "pickle":
                violations.append(f"{path.relative_to(ROOT).as_posix()}:{node.lineno}: forbidden pickle import")
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg in ("allow_pickle", "shell") and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                        violations.append(
                            f"{path.relative_to(ROOT).as_posix()}:{node.lineno}: forbidden {kw.arg}=True"
                        )
    if violations:
        raise SystemExit("\n".join(violations))
    print(f"Syntax (compileall) and AST safety check passed across {len(runtime_files)} runtime files.")


def _check_unit() -> None:
    py_exe = sys.executable
    unit_modules = [
        "tests.test_svd_math",
        "tests.test_dct_color",
        "tests.test_metrics",
        "tests.test_properties",
        "tests.test_codec_security",
    ]
    _run(py_exe, "-m", "unittest", *unit_modules, "-v")
    _run(py_exe, "verify_math.py")


def _check_integration() -> None:
    py_exe = sys.executable
    _run(py_exe, "-m", "unittest", "tests.test_integration", "-v")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tools/project_checks.py <build|format|static|unit|integration>")
    action = sys.argv[1]
    handlers = {
        "build": _check_build,
        "format": _check_format,
        "static": _check_static,
        "unit": _check_unit,
        "integration": _check_integration,
    }
    handler = handlers.get(action)
    if handler is None:
        raise SystemExit(f"Unknown check: {action}")
    handler()


if __name__ == "__main__":
    main()
