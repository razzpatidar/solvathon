#!/usr/bin/env python3
"""ChitraKala - Matrix Image Compression Lab (SVD and 2D-DCT)."""
from __future__ import annotations

import hashlib
import io
import numpy as np
from PIL import Image
import streamlit as st

from math_core import (
    SAMPLE_NAMES,
    UploadValidationError,
    break_even_max_k,
    build_dct_matrix,
    dct_basis_tiles,
    generate_sample,
    load_image_bytes,
    pack_ckz,
    rate_distortion_sweep,
    rgb_to_ycbcr,
    solve_optimal_k,
    svd_fast,
)
from math_core.types import ImageBundle, SVDResult
from ui.styles import inject_styles, render_header
from ui.tabs import color_tab, compressor, dct_tab, svd_engine_tab, viva_tab

TABS: tuple[str, ...] = (
    "Live Compressor",
    "SVD Math Engine",
    "RGB vs YCbCr",
    "SVD vs 2D-DCT",
    "Derivations & Viva",
)


@st.cache_data(show_spinner=False)
def _cached_sample(name: str, max_dim: int) -> ImageBundle:
    return generate_sample(name, size=max_dim)


@st.cache_data(show_spinner=False)
def _cached_upload(data: bytes, sha256_hex: str, label: str, max_dim: int) -> ImageBundle:
    return load_image_bytes(data, label=label, max_dim=max_dim)


@st.cache_data(show_spinner=False)
def _cached_decompose(
    sha: str, max_dim: int, color_mode: str, _bundle: ImageBundle
) -> tuple[tuple[SVDResult, ...], tuple[str, ...], np.ndarray]:
    if color_mode == "Grayscale":
        planes = _bundle.gray.astype(np.float64)
        return (svd_fast(planes),), ("Grayscale",), planes
    if color_mode == "RGB":
        planes = _bundle.rgb.astype(np.float64)
        return tuple(svd_fast(planes[:, :, c]) for c in range(3)), ("R", "G", "B"), planes
    planes = rgb_to_ycbcr(_bundle.rgb)
    return tuple(svd_fast(planes[:, :, c]) for c in range(3)), ("Y", "Cb", "Cr"), planes


@st.cache_data(show_spinner=False)
def _cached_pack(
    sha: str,
    max_dim: int,
    color_mode: str,
    k_list: tuple[int, ...],
    bits: int,
    _svds: tuple[SVDResult, ...],
) -> bytes:
    mode_norm = "GRAY" if color_mode == "Grayscale" else ("YCBCR" if color_mode == "YCbCr" else "RGB")
    return pack_ckz(_svds, k_list, bits=bits, color_mode=mode_norm)


@st.cache_data(show_spinner=False)
def _cached_rd_sweep(
    sha: str, max_dim: int, _gray_u8: np.ndarray, _svd_gray: SVDResult
) -> dict[str, dict[str, list[float]]]:
    return rate_distortion_sweep(_gray_u8, _svd_gray)


@st.cache_data(show_spinner=False)
def _cached_dct_basis(n: int = 8) -> tuple[np.ndarray, np.ndarray]:
    return build_dct_matrix(n), dct_basis_tiles(n)


def _init_state() -> None:
    defaults: dict[str, object] = {
        "image_key": "",
        "active_tab": TABS[0],
        "max_dim": 320,
        "color_mode": "RGB",
        "k": 32,
        "storage_fmt": "Quantized int8 (.ckz)",
        "view_mode": "3-Up Grid",
        "error_gain": 5,
        "y_share_pct": 65,
        "pi_bundle": None,
    }
    for key, val in defaults.items():
        st.session_state.setdefault(key, val)


def _png_bytes(img_u8: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(img_u8, mode="L" if img_u8.ndim == 2 else "RGB").save(buf, format="PNG")
    return buf.getvalue()


def main() -> None:
    st.set_page_config(
        page_title="ChitraKala - Matrix Image Compression Lab",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_styles()
    _init_state()

    with st.sidebar:
        st.markdown("### Input Image")
        source_kind = st.radio("Source", ["Built-in Sample", "Upload Image"], horizontal=True, key="source_kind")
        max_dim = int(st.selectbox("Working resolution (px)", [128, 256, 320, 384, 512], key="max_dim"))
        color_mode = str(st.selectbox("Color space", ["RGB", "YCbCr", "Grayscale"], key="color_mode"))

        if source_kind == "Built-in Sample":
            sample_name = str(st.selectbox("Mathematical sample", list(SAMPLE_NAMES), key="sample_name"))
            bundle = _cached_sample(sample_name, max_dim)
        else:
            uploaded = st.file_uploader(
                "PNG, JPEG, BMP, or WEBP (max 15 MB)",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
                key="uploader",
            )
            if uploaded is not None:
                raw_data = uploaded.getvalue()
                try:
                    bundle = _cached_upload(raw_data, hashlib.sha256(raw_data).hexdigest(), uploaded.name, max_dim)
                except UploadValidationError as exc:
                    st.error(str(exc))
                    bundle = _cached_sample(SAMPLE_NAMES[0], max_dim)
            else:
                st.info("Upload an image or switch to Built-in Sample.")
                bundle = _cached_sample(SAMPLE_NAMES[0], max_dim)

    svds, channel_names, orig_planes = _cached_decompose(bundle.sha256, max_dim, color_mode, bundle)
    m, n = bundle.gray.shape
    max_rank = svds[0].rank
    k_save_max = break_even_max_k(m, n)

    # Preserve k across color-mode switches; reset only when image identity or resolution changes.
    current_img_key = f"{bundle.sha256}:{max_dim}"
    if st.session_state["image_key"] != current_img_key:
        st.session_state["image_key"] = current_img_key
        st.session_state["k"] = int(np.clip(max(1, max_rank // 10), 1, max_rank))
        st.session_state["pi_bundle"] = None
    else:
        st.session_state["k"] = int(np.clip(st.session_state["k"], 1, max_rank))

    with st.sidebar:
        st.markdown("### Quick Presets")
        p1, p2 = st.columns(2, gap="small")
        with p1:
            st.button("k = 5", width="stretch", on_click=lambda: st.session_state.update(k=min(5, max_rank)))
            st.button("k_max", width="stretch", on_click=lambda: st.session_state.update(k=max(1, k_save_max)))
        with p2:
            st.button(
                "95% Energy",
                width="stretch",
                on_click=lambda: st.session_state.update(k=solve_optimal_k(svds, m, n, "energy_pct", 95.0)),
            )
            st.button("Reset", width="stretch", on_click=lambda: st.session_state.update(k=max(1, max_rank // 10)))

    cur_k = int(st.session_state["k"])
    render_header(
        width=n,
        height=m,
        color_mode=color_mode,
        max_rank=max_rank,
        break_even_k=k_save_max,
        is_expanding=cur_k > k_save_max,
    )

    active_tab = st.radio(
        "Workspace section",
        list(TABS),
        horizontal=True,
        label_visibility="collapsed",
        key="active_tab",
    )

    def _pack_for_current(k_list: tuple[int, ...], bits: int) -> bytes:
        return _cached_pack(bundle.sha256, max_dim, color_mode, k_list, bits, svds)

    active_bits = 16 if "int16" in str(st.session_state.get("storage_fmt", "")) else 8
    export_img: np.ndarray | None = None
    export_ckz: bytes | None = None

    match active_tab:
        case "Live Compressor":
            export_img, export_ckz, active_bits = compressor.render(
                bundle=bundle,
                color_mode=color_mode,
                svds=svds,
                orig_planes=orig_planes,
                pack_fn=_pack_for_current,
            )
        case "SVD Math Engine":
            gray_svds = svds if color_mode == "Grayscale" else _cached_decompose(bundle.sha256, max_dim, "Grayscale", bundle)[0]
            svd_engine_tab.render(
                bundle=bundle,
                svds=svds,
                channel_names=channel_names,
                gray_svd=gray_svds[0],
            )
        case "RGB vs YCbCr":
            rgb_svds = _cached_decompose(bundle.sha256, max_dim, "RGB", bundle)[0]
            ycc_svds = _cached_decompose(bundle.sha256, max_dim, "YCbCr", bundle)[0]
            color_tab.render(bundle=bundle, rgb_svds=rgb_svds, ycc_svds=ycc_svds)
        case "SVD vs 2D-DCT":
            gray_svds = svds if color_mode == "Grayscale" else _cached_decompose(bundle.sha256, max_dim, "Grayscale", bundle)[0]
            svd_g = gray_svds[0]
            d_mat, tiles = _cached_dct_basis(8)
            dct_tab.render(
                bundle=bundle,
                svd_gray=svd_g,
                d_mat=d_mat,
                basis_tiles=tiles,
                rd_sweep_fn=lambda: _cached_rd_sweep(bundle.sha256, max_dim, bundle.gray, svd_g),
            )
        case _:
            viva_tab.render()

    with st.sidebar:
        st.markdown("### Exports")
        dl_ckz = export_ckz if export_ckz is not None else _pack_for_current(tuple(cur_k for _ in svds), active_bits)
        st.download_button(
            label=f"Download .ckz ({len(dl_ckz) / 1024:.1f} KB)",
            data=dl_ckz,
            file_name=f"chitrakala_k{cur_k}_{active_bits}b.ckz",
            mime="application/octet-stream",
            width="stretch",
        )
        if export_img is not None:
            st.download_button(
                label="Download Reconstructed .png",
                data=_png_bytes(export_img),
                file_name=f"chitrakala_k{cur_k}.png",
                mime="image/png",
                width="stretch",
            )


if __name__ == "__main__":
    main()
