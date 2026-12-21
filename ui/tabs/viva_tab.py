"""Tab 5: Derivations, complexity analysis, citations, and judge viva Q&A."""
from __future__ import annotations

import streamlit as st


def render() -> None:
    left, right = st.columns(2, gap="medium")

    with left:
        st.markdown("#### Core Derivations")
        st.markdown(
            """
**1. Why we form $A^TA$ and $AA^T$**

An image matrix $A \\in \\mathbb{R}^{m \\times n}$ is rectangular and non-symmetric.
$A^TA$ ($n \\times n$) and $AA^T$ ($m \\times m$) are **square, symmetric, and positive semi-definite (PSD)**, which guarantees real eigenvalues $\\lambda_i \\ge 0$ and orthogonal eigenvectors.

**2. Singular Value Decomposition (SVD)**
$$A = U \\Sigma V^T = \\sum_{i=1}^{r} \\sigma_i u_i v_i^T, \\qquad \\sigma_i = \\sqrt{\\lambda_i}$$

**3. Eckart–Young–Mirsky Optimality (Proof Sketch)**

$A_k = \\sum_{i=1}^{k} \\sigma_i u_i v_i^T$ minimizes $\\|A - B\\|_F$ and $\\|A - B\\|_2$ over all $\\operatorname{rank}(B) \\le k$. By unitary invariance of the Frobenius norm:
$$\\|A - A_k\\|_F = \\|U(\\Sigma - \\Sigma_k)V^T\\|_F = \\sqrt{\\sum_{i=k+1}^{r} \\sigma_i^2}, \\qquad \\|A - A_k\\|_2 = \\sigma_{k+1}$$
"""
        )

    with right:
        st.markdown("#### Storage, DCT, Randomized SVD & Metrics")
        st.markdown(
            """
**4. Exact Integer Break-Even Threshold**
$$k(m + n + 1) < mn \\iff k \\le \\left\\lfloor \\frac{mn - 1}{m + n + 1} \\right\\rfloor$$
ChitraKala packs SVD into the custom **`CKZ1` binary format** with per-vector symmetric `int8`/`int16` quantization, CRC32 checksum, and bounded `zlib` decompression, measuring actual bytes rather than only parameter counts.

**5. Randomized SVD (Halko–Martinsson–Tropp 2011)**

Projects $A$ onto a Gaussian sketch $Y = (AA^T)^q A\\Omega$ ($\\Omega \\in \\mathbb{R}^{n \\times (k+p)}$), computes QR $Q$, and runs exact SVD only on the smaller $(k+p) \\times n$ matrix $B = Q^TA$, cutting cost to $O(mn(k+p))$.

**6. 2D-DCT & Quality Metrics**
$$D_{i,j} = \\alpha(i)\\cos\\!\\left(\\frac{(2j+1)i\\pi}{2N}\\right), \\quad C = DBD^T, \\quad \\text{PSNR} = 10\\log_{10}\\!\\left(\\frac{255^2}{\\text{MSE}}\\right)$$
"""
        )

    st.divider()
    st.markdown("#### Time & Space Complexity")
    st.dataframe(
        [
            {"Algorithm": "Full thin SVD (Golub–Reinsch)", "Time": "O(mn · min(m, n))", "Space": "O(mn)"},
            {"Algorithm": "Two-sided Power Iteration (CGS2)", "Time": "O(k · t · mn)", "Space": "O(k(m + n))"},
            {"Algorithm": "Randomized SVD (HMT 2011)", "Time": "O(mn(k + p) · q)", "Space": "O((k + p)(m + n))"},
            {"Algorithm": "Cached rank-k reconstruction", "Time": "O(k(m + n) + mn)", "Space": "O(mn)"},
            {"Algorithm": "8×8 Block 2D-DCT", "Time": "O(mn)", "Space": "O(mn)"},
        ],
        width="stretch",
        hide_index=True,
    )

    st.divider()
    st.markdown("#### Judge Viva Defense Q&A")
    qas = [
        (
            "Why do you show both raw Eckart–Young error and displayed uint8 error?",
            "Truncated Aₖ can step slightly below 0 or above 255. Clipping to uint8 introduces error outside ℝ^{m×n}, and in YCbCr mode BT.601 is non-orthogonal. Separating transform-domain norm checks from displayed RGB metrics keeps both values mathematically accurate.",
        ),
        (
            "Why build a custom CKZ1 binary format instead of storing .npz?",
            "First, removing ZIP directory metadata cuts ~1 KB overhead per small image. Second, per-vector symmetric int8/int16 quantization preserves peaked singular vectors much better than one global min-max range. Third, a fixed struct header + CRC32 + bounded zlib.decompressobj completely eliminates pickle and ZIP-parser attack surface.",
        ),
        (
            "Why does Real JPEG beat both SVD and our block DCT curve on photos?",
            "JPEG pairs the same 8×8 DCT and quantization table with Run-Length Encoding and adaptive Huffman entropy coding, which compresses trailing AC zeros better than general-purpose zlib alone. On low-rank graphics like 'Checkerboard & Stripes', SVD still produces smaller files.",
        ),
        (
            "Why does two-sided Power Iteration use CGS2 double Gram–Schmidt?",
            "Single classical Gram-Schmidt loses orthogonality rapidly when singular values span many orders of magnitude. Running projection twice (Kahan-Parlett CGS2) keeps orthogonality near machine epsilon (~1e-15), while iterating u ← Av, v ← Aᵀu avoids squaring κ(A) via AᵀA.",
        ),
        (
            "How are uploads and inline HTML kept safe?",
            "Uploads are capped at 15 MB, format-allowlisted (PNG/JPEG/BMP/WEBP), and pixel-capped (25 MP) against decompression bombs. The Wipe Curtain embeds only server-generated base64 PNG data URLs with zero filenames, user text, or external URLs, served on 127.0.0.1 with XSRF protection.",
        ),
    ]
    for q, a in qas:
        with st.expander(q, expanded=False):
            st.write(a)

    st.caption(
        "References: Eckart & Young (1936), Psychometrika · Halko, Martinsson & Tropp (2011), SIAM Review · "
        "Golub & Van Loan (2013), Matrix Computations · ISO/IEC 10918-1 (JPEG / ITU-T T.871) · Wang et al. (2004), IEEE TIP."
    )
