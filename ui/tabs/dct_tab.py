"""Tab 4: 3-way benchmark - CKZ1 SVD vs 8x8 Block 2D-DCT (zlib) vs Real JPEG (libjpeg)."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from math_core import (
    bits_per_pixel,
    block_dct_compress,
    pack_ckz,
    psnr,
    real_jpeg_baseline,
    ssim,
    unpack_ckz,
)
from math_core.types import ImageBundle, SVDResult
from ui.charts import fig_dct_matrix_and_tiles, fig_rd_curves


def render(
    bundle: ImageBundle,
    svd_gray: SVDResult,
    d_mat: np.ndarray,
    basis_tiles: np.ndarray,
    rd_sweep_fn,
) -> None:
    gray = bundle.gray
    m, n = gray.shape
    raw_bytes = m * n

    st.markdown("#### CKZ1 SVD vs 8×8 Block 2D-DCT vs Real JPEG (DCT + Huffman)")
    preset = st.radio(
        "Target compression tier",
        ["High Compression (Q=18)", "Balanced (Q=45)", "High Quality (Q=78)"],
        horizontal=True,
        key="dct_preset",
    )
    q_val = {"High Compression (Q=18)": 18, "Balanced (Q=45)": 45, "High Quality (Q=78)": 78}[preset]

    dct_res = block_dct_compress(gray, quality=q_val, mode="jpeg_quant", block_size=8)
    jpg_img, jpg_bytes = real_jpeg_baseline(gray, quality=q_val)

    # Match SVD CKZ1 byte size against our educational block DCT encoder via binary search.
    target = dct_res.encoded_bytes
    best_k, best_blob, best_gap = 1, pack_ckz([svd_gray], [1], bits=8, color_mode="GRAY"), target
    lo, hi = 1, svd_gray.rank
    while lo <= hi:
        mid = (lo + hi) // 2
        blob = pack_ckz([svd_gray], [mid], bits=8, color_mode="GRAY")
        gap = abs(len(blob) - target)
        if gap < best_gap:
            best_gap, best_k, best_blob = gap, mid, blob
        if len(blob) < target:
            lo = mid + 1
        else:
            hi = mid - 1

    svd_img = unpack_ckz(best_blob).clipped_channels[0]
    svd_bytes = len(best_blob)
    sparsity_pct = (1.0 - dct_res.nz_ratio) * 100.0

    def _fmt_psnr(val: float) -> str:
        return f"{val:.1f} dB" if np.isfinite(val) else "∞ dB"

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.image(svd_img, width="stretch")
        st.markdown(
            f'<div class="ck-caption">CKZ1 SVD (k={best_k}) · {svd_bytes / 1024:.1f} KB '
            f'({bits_per_pixel(svd_bytes, m, n):.2f} bpp) · {_fmt_psnr(psnr(gray, svd_img))} · SSIM {ssim(gray, svd_img):.3f}</div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.image(dct_res.reconstructed_clipped, width="stretch")
        st.markdown(
            f'<div class="ck-caption">Block DCT (Q={q_val}, {sparsity_pct:.0f}% zeros) · {dct_res.encoded_bytes / 1024:.1f} KB '
            f'({dct_res.bpp:.2f} bpp) · {_fmt_psnr(psnr(gray, dct_res.reconstructed_clipped))} · SSIM {ssim(gray, dct_res.reconstructed_clipped):.3f}</div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.image(jpg_img, width="stretch")
        st.markdown(
            f'<div class="ck-caption">Real JPEG (Q={q_val}) · {jpg_bytes / 1024:.1f} KB '
            f'({bits_per_pixel(jpg_bytes, m, n):.2f} bpp) · {_fmt_psnr(psnr(gray, jpg_img))} · SSIM {ssim(gray, jpg_img):.3f}</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    rd_col, basis_col = st.columns([1.08, 1.08], gap="medium")
    with rd_col:
        metric_pick = st.radio("Rate–Distortion metric", ["PSNR (dB)", "SSIM"], horizontal=True, key="rd_metric")
        fig_rd = fig_rd_curves(rd_sweep_fn(), metric="ssim" if metric_pick == "SSIM" else "psnr")
        st.pyplot(fig_rd, width="stretch")
        plt.close(fig_rd)
    with basis_col:
        fig_b = fig_dct_matrix_and_tiles(d_mat, basis_tiles)
        st.pyplot(fig_b, width="stretch")
        plt.close(fig_b)

    st.dataframe(
        [
            {"Property": "Basis storage", "CKZ1 SVD": "Per-image Uₖ & Vₖᵀ", "Block 2D-DCT (zlib)": "Fixed D (0 basis bytes)", "Real JPEG (libjpeg)": "Fixed D (0 basis bytes)"},
            {"Property": "Entropy coder", "CKZ1 SVD": "zlib on int8/int16", "Block 2D-DCT (zlib)": "Band-grouped zigzag + zlib", "Real JPEG (libjpeg)": "RLE + Huffman (ISO 10918)"},
            {"Property": "Compute", "CKZ1 SVD": "O(mn·min(m, n))", "Block 2D-DCT (zlib)": "O(mn) on 8×8 blocks", "Real JPEG (libjpeg)": "O(mn) integer fast DCT"},
            {"Property": "Excels on", "CKZ1 SVD": "Low-rank graphics, text, stripes", "Block 2D-DCT (zlib)": "Smooth natural photos", "Real JPEG (libjpeg)": "Natural photos (lowest bpp)"},
        ],
        width="stretch",
        hide_index=True,
    )
    st.caption(
        f"Raw grayscale baseline: {raw_bytes / 1024:.1f} KB (8.00 bpp). "
        "Try 'Typography & Grid' and 'Checkerboard & Stripes' vs 'Synthetic Landscape' to watch the curves cross."
    )
