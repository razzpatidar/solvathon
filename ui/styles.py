"""Academic Paper Lab projector-first CSS & escaped HTML helpers (UI_THEME ID-AL4)."""
from __future__ import annotations

import html
import streamlit as st

COLORS = {
    "canvas": "#F8FAFC",
    "surface": "#FFFFFF",
    "sidebar": "#F1F5F9",
    "border": "#E2E8F0",
    "text": "#0F172A",
    "muted": "#475569",
    "indigo": "#3730A3",
    "teal": "#0F766E",
    "crimson": "#E11D48",
    "emerald": "#15803D",
    "amber": "#B45309",
}

_CSS = """
<style>
  .block-container {
    padding-top: 1.25rem;
    padding-bottom: 2rem;
    max-width: 1380px;
  }
  header[data-testid="stHeader"] { background: transparent; }
  footer, #MainMenu { visibility: hidden; }
  section[data-testid="stSidebar"] { border-right: 1px solid #E2E8F0; }

  .ck-header {
    display: flex;
    flex-wrap: wrap;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    padding-bottom: 0.65rem;
    border-bottom: 1px solid #E2E8F0;
    margin-bottom: 0.75rem;
  }
  .ck-brand {
    font-family: 'Segoe UI', system-ui, -apple-system, sans-serif;
    font-size: 1.65rem;
    font-weight: 700;
    letter-spacing: -0.025em;
    color: #0F172A;
  }
  .ck-brand span { color: #3730A3; }
  .ck-sub {
    font-size: 0.92rem;
    font-weight: 500;
    color: #475569;
    margin-left: 0.5rem;
  }
  .ck-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 0.4rem;
    align-items: center;
  }
  .ck-pill {
    font-family: 'Cascadia Mono', 'JetBrains Mono', Consolas, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 0.76rem;
    font-weight: 600;
    padding: 0.22rem 0.55rem;
    border-radius: 999px;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    color: #334155;
    white-space: nowrap;
  }
  .ck-pill-accent { background: #EEF2FF; border-color: #C7D2FE; color: #3730A3; }
  .ck-pill-ok { background: #DCFCE7; border-color: #86EFAC; color: #15803D; }
  .ck-pill-bad { background: #FFE4E6; border-color: #FDA4AF; color: #BE123C; }

  /* Underline-style tab bar for active_tab radio */
  .st-key-active_tab div[role="radiogroup"] {
    gap: 0.25rem;
    border-bottom: 1px solid #E2E8F0;
    padding-bottom: 0.2rem;
    margin-bottom: 0.5rem;
  }
  .st-key-active_tab div[role="radiogroup"] > label {
    padding: 0.35rem 0.85rem;
    border-radius: 8px 8px 0 0;
    border-bottom: 2px solid transparent;
    transition: background-color 0.15s ease, border-color 0.15s ease;
  }
  .st-key-active_tab div[role="radiogroup"] > label:hover {
    background: #EEF2FF;
  }
  .st-key-active_tab div[role="radiogroup"] > label:has(input:checked) {
    border-bottom-color: #3730A3;
    background: #EEF2FF;
    color: #3730A3;
    font-weight: 600;
  }

  .ck-kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.65rem;
    margin-bottom: 0.85rem;
  }
  @media (max-width: 980px) {
    .ck-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  }
  .ck-kpi {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.72rem 0.9rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
  }
  .ck-kpi-label {
    font-size: 0.73rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #475569;
    margin-bottom: 0.2rem;
  }
  .ck-kpi-value {
    font-family: 'Cascadia Mono', 'JetBrains Mono', Consolas, monospace;
    font-variant-numeric: tabular-nums;
    font-size: 1.42rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.2;
  }
  .ck-kpi-foot {
    font-size: 0.74rem;
    color: #64748B;
    margin-top: 0.22rem;
    font-family: 'Cascadia Mono', Consolas, monospace;
    font-variant-numeric: tabular-nums;
  }

  .ck-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px;
    padding: 0.85rem 1.0rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    margin-bottom: 0.75rem;
  }
  .ck-warn {
    background: #FFE4E6;
    border: 1px solid #FDA4AF;
    border-radius: 8px;
    padding: 0.58rem 0.9rem;
    color: #9F1239;
    font-size: 0.88rem;
    font-weight: 600;
    margin-bottom: 0.75rem;
  }
  .ck-ok-banner {
    background: #DCFCE7;
    border: 1px solid #86EFAC;
    border-radius: 8px;
    padding: 0.5rem 0.85rem;
    color: #166534;
    font-size: 0.86rem;
    font-weight: 600;
    margin-bottom: 0.7rem;
  }
  .ck-badge {
    display: inline-block;
    font-family: 'Cascadia Mono', Consolas, monospace;
    font-size: 0.68rem;
    font-weight: 700;
    padding: 0.12rem 0.44rem;
    border-radius: 999px;
    letter-spacing: 0.03em;
    margin-left: 0.3rem;
    vertical-align: middle;
  }
  .ck-badge-ok { background: #DCFCE7; color: #15803D; }
  .ck-badge-warn { background: #FEF3C7; color: #B45309; }
  .ck-badge-bad { background: #FFE4E6; color: #BE123C; }
  .ck-badge-info { background: #EEF2FF; color: #3730A3; }
  .ck-caption {
    text-align: center;
    font-family: 'Cascadia Mono', Consolas, monospace;
    font-size: 0.77rem;
    font-weight: 600;
    color: #475569;
    margin-top: 0.28rem;
  }
</style>
"""


def inject_styles() -> None:
    st.markdown(_CSS, unsafe_allow_html=True)


def render_header(
    width: int,
    height: int,
    color_mode: str,
    max_rank: int,
    break_even_k: int,
    is_expanding: bool,
) -> None:
    status_cls = "ck-pill-bad" if is_expanding else "ck-pill-ok"
    status_txt = "EXPANDING" if is_expanding else "COMPRESSING"
    st.markdown(
        '<div class="ck-header">'
        '  <div>'
        '    <span class="ck-brand">Chitra<span>Kala</span></span>'
        '    <span class="ck-sub">Matrix Image Compression Lab · SVD &amp; 2D-DCT</span>'
        '  </div>'
        '  <div class="ck-pills">'
        f'    <span class="ck-pill">{int(width)}&times;{int(height)}</span>'
        f'    <span class="ck-pill ck-pill-accent">{html.escape(color_mode)}</span>'
        f'    <span class="ck-pill">r={int(max_rank)}</span>'
        f'    <span class="ck-pill">k_max={int(break_even_k)}</span>'
        f'    <span class="ck-pill {status_cls}">{status_txt}</span>'
        '  </div>'
        '</div>',
        unsafe_allow_html=True,
    )


def render_kpi_strip(items: list[tuple[str, str, str, str | None, str | None]]) -> None:
    cards: list[str] = []
    for label, value, foot, badge_text, badge_kind in items:
        badge_html = ""
        if badge_text:
            kind = badge_kind if badge_kind in ("ok", "warn", "bad", "info") else "info"
            badge_html = f'<span class="ck-badge ck-badge-{kind}">{html.escape(badge_text)}</span>'
        cards.append(
            '<div class="ck-kpi">'
            f'  <div class="ck-kpi-label">{html.escape(label)}</div>'
            f'  <div class="ck-kpi-value">{html.escape(value)}</div>'
            f'  <div class="ck-kpi-foot">{html.escape(foot)}{badge_html}</div>'
            '</div>'
        )
    st.markdown(f'<div class="ck-kpi-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
