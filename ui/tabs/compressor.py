"""Tab 1: Live Compressor - interactive rank-k lab, CKZ1 codec inspector, and decoder."""
from __future__ import annotations

import math
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from math_core import (
    CodecValidationError,
    compute_image_metrics,
    compute_svd_norm_check,
    error_map,
    inspect_ckz_header,
    reconstruct_rank_k,
    solve_optimal_k,
    storage_accounting,
    unpack_ckz,
    ycbcr_to_rgb,
)
from math_core.types import ImageBundle, SVDResult
from ui.charts import fig_error_heatmap
from ui.styles import render_kpi_strip
from ui.wipe import build_wipe_html


def _fmt_size(num_bytes: int) -> str:
    return f"{num_bytes} B" if num_bytes < 1024 else f"{num_bytes / 1024.0:.1f} KB"


def _apply_auto_k(
    svds: tuple[SVDResult, ...],
    m: int,
    n: int,
    mode_key: str,
    target_val: float,
    bits: int,
    color_mode_code: str,
) -> None:
    st.session_state["k"] = solve_optimal_k(
        svds, m, n, mode_key, target_val, bits=bits, color_mode=color_mode_code
    )


def render(
    bundle: ImageBundle,
    color_mode: str,
    svds: tuple[SVDResult, ...],
    orig_planes: np.ndarray,
    pack_fn,
) -> tuple[np.ndarray, bytes, int]:
    """Return (displayed_compressed_u8, current_ckz_bytes, active_bits)."""
    m, n = bundle.gray.shape
    max_rank = svds[0].rank
    k = int(np.clip(st.session_state["k"], 1, max_rank))
    mode_code_str = "GRAY" if color_mode == "Grayscale" else ("YCBCR" if color_mode == "YCbCr" else "RGB")

    c_sl, c_view, c_store, c_gain = st.columns([2.2, 1.1, 1.3, 0.85], gap="small")
    with c_sl:
        k = st.slider("Rank k (singular modes per channel)", 1, max_rank, key="k")
    with c_view:
        view_mode = st.radio("Comparison view", ["3-Up Grid", "Wipe Curtain"], horizontal=True, key="view_mode")
    with c_store:
        storage_fmt = st.selectbox(
            "Storage / decode mode",
            [
                "Quantized int8 (.ckz)",
                "Quantized int16 (.ckz)",
                "Raw float16 (math)",
                "Raw float32 (math)",
            ],
            key="storage_fmt",
        )
    with c_gain:
        error_gain = st.selectbox("Error gain", [1, 3, 5, 10, 20], key="error_gain")

    bits = 16 if "int16" in storage_fmt else 8
    is_quantized = storage_fmt.startswith("Quantized")

    with st.expander("Auto-k optimizer (binary search for minimum/maximum rank)", expanded=False):
        a1, a2, a3 = st.columns([1.4, 1.4, 0.9], gap="small")
        with a1:
            opt_mode = st.selectbox(
                "Target metric",
                ["Energy (%)", "PSNR (dB)", "Param Compression Ratio (×)", "Exact Max Size (KB)"],
                key="opt_mode",
            )
        with a2:
            if opt_mode == "Energy (%)":
                opt_val = st.number_input("Minimum energy %", 50.0, 99.99, 95.0, step=0.5, key="opt_e")
                mode_key = "energy_pct"
            elif opt_mode == "PSNR (dB)":
                opt_val = st.number_input("Minimum PSNR (dB)", 15.0, 60.0, 30.0, step=1.0, key="opt_p")
                mode_key = "psnr_db"
            elif opt_mode == "Param Compression Ratio (×)":
                opt_val = st.number_input("Minimum param CR", 1.1, 100.0, 5.0, step=0.5, key="opt_cr")
                mode_key = "param_cr"
            else:
                opt_val = st.number_input("Exact max CKZ1 size (KB)", 1.0, 2048.0, 25.0, step=5.0, key="opt_kb")
                mode_key = "max_kb"
        with a3:
            st.write("")
            st.write("")
            st.button(
                "Apply Auto-k",
                width="stretch",
                on_click=_apply_auto_k,
                args=(svds, m, n, mode_key, float(opt_val), bits, mode_code_str),
            )

    raw_planes_list: list[np.ndarray] = []
    clip_planes_list: list[np.ndarray] = []
    for res in svds:
        r_raw, r_clip = reconstruct_rank_k(res, k)
        raw_planes_list.append(r_raw)
        clip_planes_list.append(r_clip)

    k_list = tuple(k for _ in svds)
    ckz_bytes = pack_fn(k_list, bits)
    storage = storage_accounting(m, n, k_list, encoded_bytes=len(ckz_bytes))

    # Strict domain separation: norm check always runs in the SVD transform domain.
    orig_transform_planes = (orig_planes,) if color_mode == "Grayscale" else tuple(orig_planes[:, :, c] for c in range(3))
    norm_check = compute_svd_norm_check(color_mode, orig_transform_planes, raw_planes_list, svds, k_list)

    if color_mode == "Grayscale":
        display_orig = bundle.gray
        display_comp = unpack_ckz(ckz_bytes).clipped_channels[0] if is_quantized else clip_planes_list[0]
    elif color_mode == "RGB":
        display_orig = bundle.rgb
        if is_quantized:
            display_comp = np.stack(unpack_ckz(ckz_bytes).clipped_channels, axis=2)
        else:
            display_comp = np.stack(clip_planes_list, axis=2)
    else:
        display_orig = bundle.rgb
        if is_quantized:
            ycc_dec = np.stack(unpack_ckz(ckz_bytes).raw_channels, axis=2)
            _, display_comp = ycbcr_to_rgb(ycc_dec)
        else:
            _, display_comp = ycbcr_to_rgb(np.stack(raw_planes_list, axis=2))

    img_metrics = compute_image_metrics(display_orig, display_comp)

    cr_badge, cr_kind = ("EXPAND", "bad") if storage.is_expanding else ("SAVING", "ok")
    if math.isinf(img_metrics.psnr):
        psnr_str, psnr_badge, psnr_kind = "∞ dB", "EXACT", "ok"
    else:
        psnr_str = f"{img_metrics.psnr:.2f} dB"
        psnr_badge, psnr_kind = ("SHARP", "ok") if img_metrics.psnr >= 35.0 else (("GOOD", "info") if img_metrics.psnr >= 28.0 else ("LOSSY", "warn"))

    if storage_fmt == "Raw float32 (math)":
        size_val = _fmt_size(storage.float32_bytes)
        size_foot = f"vs {_fmt_size(storage.raw_uint8_bytes)} raw · float32"
        size_badge, size_kind = ("EXPAND", "bad") if storage.float32_bytes >= storage.raw_uint8_bytes else ("SAVING", "ok")
    elif storage_fmt == "Raw float16 (math)":
        size_val = _fmt_size(storage.float16_bytes)
        size_foot = f"vs {_fmt_size(storage.raw_uint8_bytes)} raw · float16"
        size_badge, size_kind = ("EXPAND", "bad") if storage.float16_bytes >= storage.raw_uint8_bytes else ("SAVING", "ok")
    else:
        real_cr = storage.real_cr or 0.0
        bpp = storage.bpp or 0.0
        size_val = _fmt_size(storage.encoded_bytes or 0)
        size_foot = f"{real_cr:.2f}× real · {bpp:.2f} bpp"
        size_badge, size_kind = ("EXPAND", "bad") if real_cr <= 1.0 else ("CKZ1", "ok")

    render_kpi_strip([
        ("Param Ratio", f"{storage.param_cr:.2f}×", f"k_max={storage.break_even_k}", cr_badge, cr_kind),
        ("Stored Size", size_val, size_foot, size_badge, size_kind),
        ("PSNR (Displayed)", psnr_str, f"RMSE {img_metrics.rmse:.2f} · L∞ {img_metrics.max_abs_err:.0f}", psnr_badge, psnr_kind),
        ("SSIM", f"{img_metrics.ssim:.4f}", "structural match", "HIGH" if img_metrics.ssim >= 0.9 else "MED", "ok" if img_metrics.ssim >= 0.9 else "warn"),
        ("Energy Retained", f"{norm_check.energy_retained * 100.0:.2f}%", f"k={k} of {max_rank}", color_mode, "info"),
    ])

    if storage.is_expanding:
        st.markdown(
            f'<div class="ck-warn">Storage is now EXPANDING: k={k} exceeds exact break-even '
            f'k_max={storage.break_even_k} because k(m+n+1) = {storage.param_svd:,} ≥ mn = {storage.param_orig:,}.</div>',
            unsafe_allow_html=True,
        )

    if view_mode == "Wipe Curtain":
        st.iframe(build_wipe_html(display_orig, display_comp, display_height_px=440), width="stretch", height=510, alt="Before and after comparison")
    else:
        col_o, col_c, col_e = st.columns([1, 1, 1.08], gap="medium")
        with col_o:
            st.image(display_orig, width="stretch")
            st.markdown(f'<div class="ck-caption">ORIGINAL (A) · {bundle.name}</div>', unsafe_allow_html=True)
        with col_c:
            st.image(display_comp, width="stretch")
            src_tag = f"CKZ1 int{bits} decoded" if is_quantized else "exact float truncation"
            st.markdown(f'<div class="ck-caption">COMPRESSED (A_{k}) · {src_tag}</div>', unsafe_allow_html=True)
        with col_e:
            reduce_mode = "max" if display_orig.ndim == 3 else "gray"
            err_u8 = error_map(display_orig, display_comp, gain=float(error_gain), reduce="max")
            fig = fig_error_heatmap(err_u8, gain=float(error_gain), reduce_label=reduce_mode)
            st.pyplot(fig, width="stretch")
            plt.close(fig)

    st.caption(
        f"Exact Eckart–Young ({norm_check.domain} unclipped float64): "
        f"‖A − Aₖ‖_F = {norm_check.frob_actual:.4f} vs √Σσᵢ² = {norm_check.frob_theory:.4f} "
        f"(gap {norm_check.frob_gap:.2e}) · spectral ‖A − Aₖ‖₂ = {norm_check.spec_actual:.4f} vs σₖ₊₁ = {norm_check.spec_theory:.4f}."
    )

    with st.expander("CKZ1 Binary Container Inspector & Live File Decoder", expanded=False):
        hdr = inspect_ckz_header(ckz_bytes)
        hc1, hc2, hc3, hc4 = st.columns(4)
        hc1.metric("Magic / Version", f"{hdr.magic} v{hdr.version}")
        hc2.metric("CRC32 Checksum", f"0x{hdr.crc32:08X}")
        hc3.metric("Raw Payload → Zlib", f"{_fmt_size(hdr.payload_raw_bytes)} → {_fmt_size(hdr.total_bytes - hdr.header_bytes)}")
        hc4.metric("Header Overhead", f"{hdr.header_bytes} bytes")
        st.caption(
            "Per-mode symmetric quantization (int8/int16 around 0 with float32 scale per singular vector), "
            "CRC32 integrity verification, and bounded streaming zlib decompression (no pickle, no ZIP parser)."
        )

        uploaded_ckz = st.file_uploader("Verify & decode any .ckz file", type=["ckz"], key="ckz_decoder_upload")
        if uploaded_ckz is not None:
            try:
                dec = unpack_ckz(uploaded_ckz.getvalue())
                dh = dec.header
                if dh.color_mode == "GRAY":
                    rec_vis = dec.clipped_channels[0]
                elif dh.color_mode == "RGB":
                    rec_vis = np.stack(dec.clipped_channels, axis=2)
                else:
                    _, rec_vis = ycbcr_to_rgb(np.stack(dec.raw_channels, axis=2))
                st.success(
                    f"Valid {dh.magic} v{dh.version} ({dh.n}×{dh.m}, {dh.color_mode}, int{dh.bits}, "
                    f"k={dh.k_list}, CRC32=0x{dh.crc32:08X})."
                )
                st.image(rec_vis, width="content")
            except CodecValidationError as exc:
                st.error(f"Rejected .ckz file: {exc}")

    return display_comp, ckz_bytes, bits
