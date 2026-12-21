"""Projector-ready Matplotlib figure builders matched to Academic Paper Lab palette."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from math_core.types import PowerIterResult, SVDResult

plt.rcParams.update({
    "figure.facecolor": "#FFFFFF",
    "axes.facecolor": "#FFFFFF",
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "axes.labelcolor": "#0F172A",
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "font.size": 10.2,
    "axes.titlesize": 11.2,
    "axes.titleweight": "bold",
    "legend.frameon": True,
    "legend.facecolor": "#FFFFFF",
    "legend.edgecolor": "#E2E8F0",
})

INDIGO = "#3730A3"
TEAL = "#0F766E"
CRIMSON = "#E11D48"
AMBER = "#B45309"
SLATE = "#64748B"


def fig_spectrum_and_energy(
    svds: tuple[SVDResult, ...],
    channel_names: tuple[str, ...],
    active_k: int,
    log_scale: bool = True,
) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.5), dpi=130, layout="constrained")
    palette = [INDIGO, TEAL, AMBER] if len(svds) == 3 else [INDIGO]

    for idx, (res, cname) in enumerate(zip(svds, channel_names)):
        xs = np.arange(1, res.rank + 1)
        color = palette[idx % len(palette)]
        ax1.plot(xs, np.maximum(res.S, 1e-12) if log_scale else res.S, color=color, linewidth=2.1, label=cname)
        ax2.plot(xs, res.energy_cumsum * 100.0, color=color, linewidth=2.1, label=cname)

    if log_scale:
        ax1.set_yscale("log")
    ax1.axvline(active_k, color=CRIMSON, linestyle="--", linewidth=1.6, label=f"k = {active_k}")
    ax1.set_title("Singular Value Spectrum (σᵢ)")
    ax1.set_xlabel("Mode index i")
    ax1.set_ylabel("Singular value σᵢ")
    ax1.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax1.legend(loc="best", fontsize=8.8)

    ax2.axvline(active_k, color=CRIMSON, linestyle="--", linewidth=1.6, label=f"k = {active_k}")
    ax2.axhline(95.0, color=SLATE, linestyle=":", linewidth=1.2, label="95% energy")
    ax2.set_title("Cumulative Energy Retained")
    ax2.set_xlabel("Rank k")
    ax2.set_ylabel("Energy E(k) [%]")
    ax2.set_ylim(0, 104)
    ax2.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax2.legend(loc="lower right", fontsize=8.8)
    return fig


def fig_error_heatmap(err_u8: np.ndarray, gain: float, reduce_label: str = "max") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(3.8, 3.6), dpi=130, layout="constrained")
    im = ax.imshow(err_u8, cmap="magma", vmin=0, vmax=255)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(f"|A − Aₖ| {reduce_label}-ch (×{gain:g})", fontsize=10.3)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8)
    return fig


def fig_rank_one_pair(layer: np.ndarray, cumulative_u8: np.ndarray, mode_i: int) -> plt.Figure:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.2, 3.05), dpi=130, layout="constrained")
    vmax = max(1e-6, float(np.max(np.abs(layer))))
    ax1.imshow(layer, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    ax1.set_title(f"Layer σ{mode_i}·u{mode_i}·v{mode_i}ᵀ", fontsize=10.3)
    ax1.set_xticks([])
    ax1.set_yticks([])

    ax2.imshow(cumulative_u8, cmap="gray" if cumulative_u8.ndim == 2 else None, vmin=0, vmax=255)
    ax2.set_title(f"Cumulative A_{mode_i}", fontsize=10.3)
    ax2.set_xticks([])
    ax2.set_yticks([])
    return fig


def fig_power_iter_convergence(pi_res: PowerIterResult) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(7.2, 2.9), dpi=130, layout="constrained")
    cmap = plt.get_cmap("viridis")
    count = max(1, len(pi_res.residuals_per_mode))
    for idx, hist in enumerate(pi_res.residuals_per_mode):
        if not hist:
            continue
        ys = np.maximum(np.asarray(hist, dtype=np.float64), 1e-16)
        ax.plot(np.arange(1, len(ys) + 1), ys, linewidth=1.8, color=cmap(idx / count), label=f"Mode {idx + 1}")
    ax.set_yscale("log")
    ax.set_title("Two-Sided Power Iteration (CGS2) Convergence")
    ax.set_xlabel("Iteration t")
    ax.set_ylabel("Sign-invariant ‖vₜ − ±vₜ₋₁‖₂")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    if count <= 8:
        ax.legend(ncol=min(4, count), fontsize=8.3, loc="best")
    return fig


def fig_ycbcr_spectra(svds: tuple[SVDResult, SVDResult, SVDResult], k_alloc: tuple[int, int, int]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8.6, 3.15), dpi=130, layout="constrained")
    for res, lbl, col, kk in zip(
        svds,
        ("Y (Luminance)", "Cb (Blue Chroma)", "Cr (Red Chroma)"),
        (INDIGO, TEAL, AMBER),
        k_alloc,
    ):
        xs = np.arange(1, res.rank + 1)
        s0 = max(1e-12, float(res.S[0]))
        ax.plot(xs, np.maximum(res.S / s0, 1e-6), color=col, linewidth=2.2, label=f"{lbl} (k={kk})")
        ax.axvline(kk, color=col, linestyle=":", linewidth=1.3, alpha=0.8)
    ax.set_yscale("log")
    ax.set_title("Normalized Singular Values (σᵢ / σ₁): Luminance vs Chrominance")
    ax.set_xlabel("Mode index i")
    ax.set_ylabel("Normalized σᵢ / σ₁ (log)")
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.legend(loc="upper right", fontsize=9.0)
    return fig


def fig_rd_curves(rd_data: dict[str, dict[str, list[float]]], metric: str = "psnr") -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 3.7), dpi=130, layout="constrained")
    y_key = "ssim" if metric == "ssim" else "psnr"
    y_label = "SSIM (higher is better)" if metric == "ssim" else "PSNR [dB] (higher is better)"

    ax.plot(rd_data["svd"]["bpp"], rd_data["svd"][y_key], "-o", color=INDIGO, linewidth=2.2, markersize=5, label="Quantized SVD (CKZ1)")
    ax.plot(rd_data["dct"]["bpp"], rd_data["dct"][y_key], "-s", color=TEAL, linewidth=2.2, markersize=5, label="8×8 Block DCT (band zlib)")
    if "jpeg" in rd_data:
        ax.plot(rd_data["jpeg"]["bpp"], rd_data["jpeg"][y_key], "--^", color=AMBER, linewidth=1.9, markersize=4.5, label="Real JPEG (DCT + Huffman)")

    ax.set_title(f"Rate–Distortion ({metric.upper()} vs Real BPP)")
    ax.set_xlabel("Actual Stored Rate [bits per pixel]")
    ax.set_ylabel(y_label)
    ax.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.legend(loc="lower right", fontsize=8.3)
    return fig


def fig_dct_matrix_and_tiles(d_mat: np.ndarray, tiles: np.ndarray) -> plt.Figure:
    fig = plt.figure(figsize=(6.4, 3.35), dpi=130, layout="constrained")
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05])

    ax_d = fig.add_subplot(gs[0, 0])
    im = ax_d.imshow(d_mat, cmap="RdBu_r", vmin=-0.5, vmax=0.5)
    ax_d.set_title("Orthonormal DCT Matrix D (8×8)", fontsize=10.2)
    ax_d.set_xlabel("Column j (pixel)")
    ax_d.set_ylabel("Row i (frequency)")
    fig.colorbar(im, ax=ax_d, fraction=0.046, pad=0.04)

    n = d_mat.shape[0]
    pad = 1
    canvas = np.full((n * (n + pad) - pad, n * (n + pad) - pad), np.nan, dtype=np.float64)
    for u in range(n):
        for v in range(n):
            tile = tiles[u * n + v]
            t_max = max(1e-8, float(np.max(np.abs(tile))))
            r0, c0 = u * (n + pad), v * (n + pad)
            canvas[r0:r0 + n, c0:c0 + n] = tile / t_max

    ax_t = fig.add_subplot(gs[0, 1])
    ax_t.imshow(canvas, cmap="gray", vmin=-1.0, vmax=1.0)
    ax_t.set_title("64 2D-DCT Basis Tiles (dᵤ dᵥᵀ)", fontsize=10.2)
    ax_t.set_xticks([])
    ax_t.set_yticks([])
    return fig
