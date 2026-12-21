"""Tab 3: RGB vs YCbCr - equal-budget luminance-weighted SVD and CKZ1 byte parity."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from math_core import (
    allocate_ycbcr_ranks,
    pack_ckz,
    psnr,
    reconstruct_rank_k,
    ssim,
    ycbcr_to_rgb,
)
from math_core.types import ImageBundle, SVDResult
from ui.charts import fig_ycbcr_spectra


def render(
    bundle: ImageBundle,
    rgb_svds: tuple[SVDResult, SVDResult, SVDResult],
    ycc_svds: tuple[SVDResult, SVDResult, SVDResult],
) -> None:
    max_rank = rgb_svds[0].rank
    k_base = int(np.clip(st.session_state["k"], 1, max_rank))
    total_budget = 3 * k_base

    st.markdown("#### Equal-Budget Color Space Allocation (Human Visual System)")
    c1, c2 = st.columns([1.4, 1.15], gap="medium")
    with c1:
        y_share = st.slider(
            "Luminance (Y) share of total rank budget K = 3k",
            33, 80, key="y_share_pct", format="%d%%",
        )
    k_y, k_cb, k_cr = allocate_ycbcr_ranks(total_budget, max_rank, y_share_pct=float(y_share))
    with c2:
        st.markdown(
            f'<div class="ck-card" style="margin-top:0.35rem; font-family: \'Cascadia Mono\', Consolas, monospace; font-size:0.85rem;">'
            f'Budget K = <b>{total_budget}</b> &nbsp;|&nbsp; '
            f'RGB: <b>({k_base}, {k_base}, {k_base})</b> &nbsp;|&nbsp; '
            f'YCbCr: <b>({k_y}, {k_cb}, {k_cr})</b>'
            f'</div>',
            unsafe_allow_html=True,
        )

    rgb_img = np.stack([reconstruct_rank_k(s, k_base)[1] for s in rgb_svds], axis=2)
    y_raw, _ = reconstruct_rank_k(ycc_svds[0], k_y)
    cb_raw, _ = reconstruct_rank_k(ycc_svds[1], k_cb)
    cr_raw, _ = reconstruct_rank_k(ycc_svds[2], k_cr)
    _, ycc_img = ycbcr_to_rgb(np.stack([y_raw, cb_raw, cr_raw], axis=2))

    rgb_bytes = len(pack_ckz(rgb_svds, (k_base, k_base, k_base), bits=8, color_mode="RGB"))
    ycc_bytes = len(pack_ckz(ycc_svds, (k_y, k_cb, k_cr), bits=8, color_mode="YCBCR"))

    p_rgb, p_ycc = psnr(bundle.rgb, rgb_img), psnr(bundle.rgb, ycc_img)
    s_rgb, s_ycc = ssim(bundle.rgb, rgb_img), ssim(bundle.rgb, ycc_img)
    dp = (p_ycc - p_rgb) if (np.isfinite(p_rgb) and np.isfinite(p_ycc)) else 0.0

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("RGB PSNR", f"{p_rgb:.2f} dB" if np.isfinite(p_rgb) else "∞ dB")
    k2.metric("YCbCr PSNR", f"{p_ycc:.2f} dB" if np.isfinite(p_ycc) else "∞ dB", delta=f"{dp:+.2f} dB")
    k3.metric("RGB SSIM", f"{s_rgb:.4f}")
    k4.metric("YCbCr SSIM", f"{s_ycc:.4f}", delta=f"{s_ycc - s_rgb:+.4f}")
    k5.metric("CKZ1 Bytes (RGB / YCbCr)", f"{rgb_bytes / 1024:.1f} / {ycc_bytes / 1024:.1f} KB")

    col_l, col_r = st.columns(2, gap="medium")
    with col_l:
        st.image(rgb_img, width="stretch")
        st.markdown(f'<div class="ck-caption">Equal RGB ({k_base}, {k_base}, {k_base}) · sum={3 * k_base}</div>', unsafe_allow_html=True)
    with col_r:
        st.image(ycc_img, width="stretch")
        st.markdown(f'<div class="ck-caption">YCbCr ({k_y}, {k_cb}, {k_cr}) · sum={k_y + k_cb + k_cr}</div>', unsafe_allow_html=True)

    fig = fig_ycbcr_spectra(ycc_svds, (k_y, k_cb, k_cr))
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    st.caption(
        "BT.601 separates luminance (Y) from chrominance (Cb, Cr). Because chroma has lower spatial energy, "
        "shifting rank toward Y preserves edges better at equal parameter count."
    )
