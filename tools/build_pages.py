#!/usr/bin/env python3
"""Build a clean static HTML verification report for GitHub Pages."""
from __future__ import annotations

import argparse
import html
from pathlib import Path
import shutil

FIGURES: tuple[tuple[str, str, str], ...] = (
    ("spectrum_energy.png", "Singular Value Spectrum and Energy", "Log-scale singular values and cumulative energy curve with active rank marker."),
    ("power_iter_convergence.png", "Two-Sided Power Iteration (CGS2)", "Sign-invariant subspace convergence residual per extracted mode."),
    ("ycbcr_spectra.png", "Luminance vs Chrominance Decay", "Normalized singular values for Y, Cb, and Cr under BT.601."),
    ("rd_psnr.png", "Three-Way Rate-Distortion Curve", "CKZ1 SVD vs 8x8 block 2D-DCT (band-grouped zlib) vs real JPEG (libjpeg)."),
    ("dct_basis.png", "Orthonormal 8x8 DCT Basis", "Matrix D heatmap alongside its 64 outer-product basis tiles."),
)


def build_site(figures_dir: Path, report_path: Path, out_dir: Path, version: str = "1.0.0") -> None:
    if out_dir.exists():
        shutil.rmtree(out_dir)
    fig_out = out_dir / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)

    if report_path.is_file():
        raw = report_path.read_bytes()
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            report_text = raw.decode("utf-16")
        else:
            report_text = raw.decode("utf-8-sig", errors="replace")
    else:
        report_text = "Verification report not provided."
    cards: list[str] = []
    for filename, title, caption in FIGURES:
        src = figures_dir / filename
        if not src.is_file():
            continue
        shutil.copy2(src, fig_out / filename)
        cards.append(
            '<article class="card">'
            f'  <h2>{html.escape(title)}</h2>'
            f'  <img src="figures/{html.escape(filename)}" alt="{html.escape(title)}" loading="lazy" />'
            f'  <p>{html.escape(caption)}</p>'
            '</article>'
        )

    page = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>ChitraKala v{html.escape(version)} - Verification Report</title>
  <style>
    :root {{
      --canvas: #F8FAFC;
      --surface: #FFFFFF;
      --border: #E2E8F0;
      --text: #0F172A;
      --muted: #475569;
      --accent: #3730A3;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--canvas);
      color: var(--text);
      font-family: system-ui, -apple-system, 'Segoe UI', sans-serif;
      line-height: 1.5;
    }}
    main {{
      max-width: 1120px;
      margin: 0 auto;
      padding: 2rem 1.25rem 3rem;
    }}
    header {{
      border-bottom: 1px solid var(--border);
      padding-bottom: 1rem;
      margin-bottom: 1.5rem;
    }}
    h1 {{
      margin: 0 0 0.25rem;
      font-size: 2rem;
      letter-spacing: -0.02em;
    }}
    h1 span {{ color: var(--accent); }}
    .meta {{
      color: var(--muted);
      font-size: 0.95rem;
      margin: 0;
    }}
    .note {{
      background: #EEF2FF;
      border: 1px solid #C7D2FE;
      border-radius: 8px;
      padding: 0.85rem 1rem;
      margin: 1.25rem 0;
      font-size: 0.93rem;
    }}
    pre {{
      background: #0F172A;
      color: #F8FAFC;
      border-radius: 10px;
      padding: 1rem 1.15rem;
      overflow-x: auto;
      font-family: ui-monospace, 'Cascadia Mono', Consolas, monospace;
      font-size: 0.85rem;
      line-height: 1.45;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
      gap: 1rem;
      margin-top: 1.25rem;
    }}
    @media (max-width: 560px) {{
      .grid {{ grid-template-columns: 1fr; }}
    }}
    .card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1rem;
      box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
    }}
    .card h2 {{
      margin: 0 0 0.65rem;
      font-size: 1.05rem;
    }}
    .card img {{
      width: 100%;
      height: auto;
      display: block;
      border-radius: 6px;
      border: 1px solid var(--border);
    }}
    .card p {{
      margin: 0.6rem 0 0;
      font-size: 0.88rem;
      color: var(--muted);
    }}
    code {{
      font-family: ui-monospace, 'Cascadia Mono', Consolas, monospace;
      background: #E2E8F0;
      padding: 0.1rem 0.35rem;
      border-radius: 4px;
      font-size: 0.88em;
    }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>Chitra<span>Kala</span> v{html.escape(version)}</h1>
      <p class="meta">Matrix Image Compression Lab (SVD, CKZ1 Binary Codec, BT.601 YCbCr, and 8x8 2D-DCT) - Static CI Verification Report</p>
    </header>

    <div class="note">
      This static page is generated automatically from CI via <code>verify_math.py --export-figures</code>.
      GitHub Pages cannot execute a Python Streamlit server; to run the interactive 5-tab app locally:
      <code>uv sync --locked --python 3.15</code> then <code>uv run --no-sync streamlit run streamlit_app.py</code>.
    </div>

    <section>
      <h2>Mathematical Verification Output</h2>
      <pre>{html.escape(report_text)}</pre>
    </section>

    <section class="grid">
      {"".join(cards)}
    </section>
  </main>
</body>
</html>
"""
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    print(f"Built static site at {out_dir} ({len(cards)} figures)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build static GitHub Pages report for ChitraKala.")
    parser.add_argument("--figures", type=Path, default=Path("figures_out"))
    parser.add_argument("--report", type=Path, default=Path("figures_out/verify_report.txt"))
    parser.add_argument("--out", type=Path, default=Path("site"))
    parser.add_argument("--version", default="1.0.0")
    args = parser.parse_args()
    build_site(args.figures, args.report, args.out, version=args.version)


if __name__ == "__main__":
    main()
