"""Tab 2: SVD Math Engine - spectrum, rank-1 layers, Eckart-Young, and 3-algorithm benchmark."""
from __future__ import annotations

import time
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from math_core import (
    eckart_young_table,
    rank_one_layer,
    reconstruct_rank_k,
    svd_fast,
    svd_power_iteration,
    svd_randomized,
)
from math_core.types import ImageBundle, SVDResult
from ui.charts import (
    fig_power_iter_convergence,
    fig_rank_one_pair,
    fig_spectrum_and_energy,
)


def render(
    bundle: ImageBundle,
    svds: tuple[SVDResult, ...],
    channel_names: tuple[str, ...],
    gray_svd: SVDResult,
) -> None:
    max_rank = svds[0].rank
    active_k = int(np.clip(st.session_state["k"], 1, max_rank))

    left, right = st.columns([1.28, 1.0], gap="medium")
    with left:
        st.markdown("#### Spectral Decay & Energy")
        log_scale = st.toggle("Log scale for singular values σᵢ", value=True, key="spec_log")
        fig_spec = fig_spectrum_and_energy(svds, channel_names, active_k=active_k, log_scale=log_scale)
        st.pyplot(fig_spec, width="stretch")
        plt.close(fig_spec)

    with right:
        st.markdown("#### Rank-1 Layer Explorer")
        max_layer = min(60, gray_svd.rank)
        mode_i = st.slider("Outer-product layer i (σᵢ · uᵢ · vᵢᵀ)", 1, max_layer, min(3, max_layer), key="rank1_i")
        layer = rank_one_layer(gray_svd, mode_i)
        _, cum_u8 = reconstruct_rank_k(gray_svd, mode_i)
        fig_r1 = fig_rank_one_pair(layer, cum_u8, mode_i=mode_i)
        st.pyplot(fig_r1, width="stretch")
        plt.close(fig_r1)
        st.caption(f"σ_{mode_i} = {gray_svd.S[mode_i - 1]:.2f} · Cumulative energy = {gray_svd.energy_cumsum[mode_i - 1] * 100.0:.2f}%")

    st.markdown("##### First 5 Cumulative Rank-1 Approximations")
    thumb_cols = st.columns(min(5, gray_svd.rank), gap="small")
    for idx, col in enumerate(thumb_cols, start=1):
        with col:
            _, t_img = reconstruct_rank_k(gray_svd, idx)
            st.image(t_img, width="stretch")
            st.markdown(f'<div class="ck-caption">A_{idx} · {gray_svd.energy_cumsum[idx - 1] * 100:.1f}%</div>', unsafe_allow_html=True)

    st.divider()

    st.markdown("#### Eckart–Young–Mirsky Optimality Verification (Grayscale Matrix A)")
    gray_f = bundle.gray.astype(np.float64)
    r = gray_svd.rank
    sample_ks = sorted({k for k in (1, 5, 15, active_k, max(1, r // 4), max(1, r // 2)) if 1 <= k <= r})
    rows = eckart_young_table(gray_f, gray_svd, sample_ks, seed=0)

    st.dataframe(
        [
            {
                "Rank k": row.k,
                "Theory √Σσ²": f"{row.frob_theory:.4f}",
                "Actual Raw ‖A−Aₖ‖_F": f"{row.frob_actual_raw:.4f}",
                "Gap": f"{row.frob_gap:.2e}",
                "Clipped uint8": f"{row.frob_clipped:.2f}",
                "Random Rank-k Baseline": f"{row.random_baseline_frob:.2f}",
                "Energy %": f"{row.energy_pct:.2f}%",
                "Status": "VERIFIED" if row.verified else "CHECK",
            }
            for row in rows
        ],
        width="stretch",
        hide_index=True,
    )
    if all(row.verified for row in rows):
        st.markdown(
            '<div class="ck-ok-banner">VERIFIED: Raw float64 error matches theoretical '
            '√(Σ σᵢ²) and beats random orthonormal rank-k projections at every tested rank.</div>',
            unsafe_allow_html=True,
        )

    st.divider()

    st.markdown("#### Algorithm Benchmark: Golub–Reinsch vs Power Iteration (CGS2) vs Randomized SVD")
    p1, p2, p3 = st.columns([1.45, 0.95, 0.95], gap="small")
    with p1:
        pi_source = st.selectbox(
            "Input matrix",
            ["2×2 Textbook Matrix [[3,2],[2,3]]", "16×16 Real Image Crop", "24×24 Real Image Crop"],
            key="pi_source",
        )
    with p2:
        max_modes = 2 if pi_source.startswith("2×2") else 12
        pi_k = st.slider("Modes k", 1, max_modes, min(6, max_modes), key="pi_k")
    with p3:
        st.write("")
        st.write("")
        run_bench = st.button("Run 3-Way Benchmark", width="stretch", type="primary")

    if run_bench:
        if pi_source.startswith("2×2"):
            mat = np.array([[3.0, 2.0], [2.0, 3.0]], dtype=np.float64)
        else:
            side = 16 if pi_source.startswith("16×16") else 24
            h, w = bundle.gray.shape
            r0, c0 = max(0, h // 2 - side // 2), max(0, w // 2 - side // 2)
            mat = bundle.gray[r0:r0 + side, c0:c0 + side].astype(np.float64)

        t0 = time.perf_counter()
        ref = svd_fast(mat)
        t_lapack = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        pi_res = svd_power_iteration(mat, k=pi_k, tol=1e-10, max_iter=500, seed=42)
        t_pi = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        rsvd = svd_randomized(mat, k=pi_k, oversample=8, power_iters=2, seed=42)
        t_rsvd = (time.perf_counter() - t0) * 1000.0

        st.session_state["pi_bundle"] = (pi_source, mat, ref, pi_res, rsvd, t_lapack, t_pi, t_rsvd)

    pi_bundle = st.session_state.get("pi_bundle")
    if pi_bundle is not None:
        src_name, mat, ref, pi_res, rsvd, t_lapack, t_pi, t_rsvd = pi_bundle
        kk = len(pi_res.S)
        ref_rec, _ = reconstruct_rank_k(ref, kk)
        ref_norm = max(1e-12, float(np.linalg.norm(ref_rec, ord="fro")))

        pi_rec = (pi_res.U * pi_res.S) @ pi_res.Vt
        rsvd_rec = (rsvd.U * rsvd.S) @ rsvd.Vt

        st.dataframe(
            [
                {"Algorithm": "Golub–Reinsch (LAPACK)", "Time (ms)": f"{t_lapack:.3f}", "Max |Δσ|": "0 (ref)", "Rank-k Rel Error": "0 (ref)", "Notes": "O(mn·min(m,n)) exact baseline"},
                {"Algorithm": "Two-Sided Power Iter (CGS2)", "Time (ms)": f"{t_pi:.3f}", "Max |Δσ|": f"{float(np.max(np.abs(ref.S[:kk] - pi_res.S))):.2e}", "Rank-k Rel Error": f"{float(np.linalg.norm(ref_rec - pi_rec, 'fro') / ref_norm):.2e}", "Notes": f"{sum(pi_res.converged_per_mode)}/{kk} converged"},
                {"Algorithm": "Randomized SVD (HMT 2011)", "Time (ms)": f"{t_rsvd:.3f}", "Max |Δσ|": f"{float(np.max(np.abs(ref.S[:kk] - rsvd.S))):.2e}", "Rank-k Rel Error": f"{float(np.linalg.norm(ref_rec - rsvd_rec, 'fro') / ref_norm):.2e}", "Notes": f"p={rsvd.oversample}, q={rsvd.power_iters}, O(mn(k+p))"},
            ],
            width="stretch",
            hide_index=True,
        )

        fig_pi = fig_power_iter_convergence(pi_res)
        st.pyplot(fig_pi, width="stretch")
        plt.close(fig_pi)

        if src_name.startswith("2×2"):
            st.code(
                f"A =\n{mat}\n\nσ_power = {np.round(pi_res.S, 10)}\n\nU =\n{np.round(pi_res.U, 6)}\n\nV^T =\n{np.round(pi_res.Vt, 6)}",
                language="text",
            )
