#!/usr/bin/env python3
"""Standalone CLI theorem verifier for ChitraKala (and optional PNG backup export)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

from math_core import (
    RGB_TO_YCBCR,
    YCBCR_TO_RGB,
    allocate_ycbcr_ranks,
    block_dct_compress,
    break_even_max_k,
    build_dct_matrix,
    dct_basis_tiles,
    eckart_young_table,
    generate_sample,
    pack_ckz,
    rate_distortion_sweep,
    reconstruct_rank_k,
    rgb_to_ycbcr,
    storage_accounting,
    svd_fast,
    svd_power_iteration,
    svd_randomized,
    unpack_ckz,
    ycbcr_to_rgb,
)


def _check_textbook_2x2() -> tuple[bool, str]:
    a = np.array([[3.0, 2.0], [2.0, 3.0]], dtype=np.float64)
    res = svd_fast(a)
    s_err = float(np.max(np.abs(res.S - np.array([5.0, 1.0]))))
    rec_err = float(np.linalg.norm(a - (res.U * res.S) @ res.Vt, ord="fro"))
    return s_err < 1e-12 and rec_err < 1e-12, f"sigma_err={s_err:.2e}, recon_err={rec_err:.2e}"


def _check_orthogonality() -> tuple[bool, str]:
    a = generate_sample("Synthetic Landscape", size=128).gray.astype(np.float64)
    res = svd_fast(a)
    eye = np.eye(res.rank)
    u_err = float(np.max(np.abs(res.U.T @ res.U - eye)))
    v_err = float(np.max(np.abs(res.Vt @ res.Vt.T - eye)))
    return u_err < 1e-12 and v_err < 1e-12, f"||U^TU-I||_inf={u_err:.2e}, ||VV^T-I||_inf={v_err:.2e}"


def _check_full_reconstruction() -> tuple[bool, str]:
    a = generate_sample("Zone Plate Chart", size=128).gray.astype(np.float64)
    res = svd_fast(a)
    raw, _ = reconstruct_rank_k(res, res.rank)
    rel_err = float(np.linalg.norm(a - raw, ord="fro") / max(1e-12, np.linalg.norm(a, ord="fro")))
    return rel_err < 1e-12, f"rel_frob_err={rel_err:.2e}"


def _check_power_iteration() -> tuple[bool, str]:
    patch = generate_sample("Synthetic Landscape", size=128).gray[20:36, 40:56].astype(np.float64)
    ref = svd_fast(patch)
    pi = svd_power_iteration(patch, k=6, tol=1e-10, max_iter=500, seed=42)
    s_err = float(np.max(np.abs(ref.S[:6] - pi.S)))
    u_orth = float(np.max(np.abs(pi.U.T @ pi.U - np.eye(6))))
    ref_rec, _ = reconstruct_rank_k(ref, 6)
    rel_err = float(np.linalg.norm(ref_rec - (pi.U * pi.S) @ pi.Vt, ord="fro") / max(1e-12, np.linalg.norm(ref_rec, ord="fro")))
    return s_err < 1e-6 and rel_err < 1e-7 and u_orth < 1e-12, f"max_sigma_err={s_err:.2e}, cgs2_orth={u_orth:.2e}, rel_err={rel_err:.2e}"


def _check_randomized_svd() -> tuple[bool, str]:
    a = generate_sample("Geometric Emblem", size=128).gray.astype(np.float64)
    ref = svd_fast(a)
    rsvd = svd_randomized(a, k=16, oversample=10, power_iters=2, seed=42)
    ref_rec, _ = reconstruct_rank_k(ref, 16)
    opt_err = float(np.linalg.norm(a - ref_rec, ord="fro"))
    got_err = float(np.linalg.norm(a - (rsvd.U * rsvd.S) @ rsvd.Vt, ord="fro"))
    ratio = got_err / max(1e-12, opt_err)
    top8_rtol = float(np.max(np.abs(ref.S[:8] - rsvd.S[:8]) / ref.S[:8]))
    return ratio <= 1.01 and top8_rtol < 1e-4, f"err/opt={ratio:.6f}, top8_rtol={top8_rtol:.2e}"


def _check_eckart_young() -> tuple[bool, str]:
    a = generate_sample("Geometric Emblem", size=128).gray.astype(np.float64)
    rows = eckart_young_table(a, svd_fast(a), [1, 5, 20, 50], seed=0)
    max_gap = max(r.frob_gap for r in rows)
    max_spec = max(abs(r.spec_actual_raw - r.spec_theory) for r in rows)
    return all(r.verified for r in rows), f"max_frob_gap={max_gap:.2e}, max_spec_gap={max_spec:.2e}"


def _check_break_even() -> tuple[bool, str]:
    for m, n in ((256, 256), (120, 200), (512, 512), (99, 131)):
        k_max = break_even_max_k(m, n)
        if storage_accounting(m, n, [k_max]).is_expanding or not storage_accounting(m, n, [k_max + 1]).is_expanding:
            return False, f"Failed bound at ({m},{n}) k={k_max}"
    return True, "checked (256,256), (120,200), (512,512), (99,131)"


def _check_dct_orthonormality() -> tuple[bool, str]:
    d = build_dct_matrix(8)
    orth_err = float(np.max(np.abs(d.T @ d - np.eye(8))))
    sample = generate_sample("Synthetic Landscape", size=123)
    exact = block_dct_compress(sample.gray, mode="exact", block_size=8)
    rt_err = float(np.linalg.norm(sample.gray.astype(np.float64) - exact.reconstructed_raw, ord="fro"))
    return orth_err < 1e-12 and rt_err < 1e-10, f"||D^TD-I||_inf={orth_err:.2e}, odd123_rt_err={rt_err:.2e}"


def _check_color_and_ckz1() -> tuple[bool, str]:
    mat_err = float(np.max(np.abs(RGB_TO_YCBCR @ YCBCR_TO_RGB - np.eye(3))))
    sample = generate_sample("Synthetic Landscape", size=128)
    rgb_raw, _ = ycbcr_to_rgb(rgb_to_ycbcr(sample.rgb))
    rt_err = float(np.max(np.abs(sample.rgb.astype(np.float64) - rgb_raw)))
    alloc = allocate_ycbcr_ranks(90, 128, 65.0)
    svds = [svd_fast(sample.rgb[:, :, c]) for c in range(3)]
    blob = pack_ckz(svds, [12, 12, 12], bits=8, color_mode="RGB")
    dec = unpack_ckz(blob)
    rep = storage_accounting(128, 128, [12, 12, 12], encoded_bytes=len(blob))
    ok = (
        mat_err < 1e-12
        and rt_err < 1e-10
        and sum(alloc) == 90
        and dec.header.magic == "CKZ1"
        and rep.real_cr is not None
        and rep.real_cr > 1.0
    )
    return ok, f"M_err={mat_err:.2e}, rt_err={rt_err:.2e}, k_alloc={alloc}, crc=0x{dec.header.crc32:08X}, real_CR={rep.real_cr:.2f}x"


def _export_figures(out_dir: Path) -> None:
    from ui.charts import (
        fig_dct_matrix_and_tiles,
        fig_power_iter_convergence,
        fig_rd_curves,
        fig_spectrum_and_energy,
        fig_ycbcr_spectra,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    sample = generate_sample("Synthetic Landscape", size=256)
    svd_gray = svd_fast(sample.gray)
    ycc = rgb_to_ycbcr(sample.rgb)
    ycc_svds = (svd_fast(ycc[:, :, 0]), svd_fast(ycc[:, :, 1]), svd_fast(ycc[:, :, 2]))
    pi_res = svd_power_iteration(sample.gray[20:36, 40:56], k=6)
    rd = rate_distortion_sweep(sample.gray, svd_gray)

    fig_spectrum_and_energy((svd_gray,), ("Grayscale",), active_k=24).savefig(out_dir / "spectrum_energy.png")
    fig_power_iter_convergence(pi_res).savefig(out_dir / "power_iter_convergence.png")
    fig_ycbcr_spectra(ycc_svds, allocate_ycbcr_ranks(72, 256, 65.0)).savefig(out_dir / "ycbcr_spectra.png")
    fig_rd_curves(rd, metric="psnr").savefig(out_dir / "rd_psnr.png")
    fig_dct_matrix_and_tiles(build_dct_matrix(8), dct_basis_tiles(8)).savefig(out_dir / "dct_basis.png")
    print(f"Exported 5 backup PNG figures to {out_dir}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ChitraKala mathematical invariants.")
    parser.add_argument("--export-figures", action="store_true")
    args = parser.parse_args()

    checks = [
        ("1. Textbook 2x2 SVD", _check_textbook_2x2),
        ("2. Factor Orthogonality", _check_orthogonality),
        ("3. Exact Reconstruction", _check_full_reconstruction),
        ("4. Power Iter (CGS2) vs LAPACK", _check_power_iteration),
        ("5. Randomized SVD (HMT 2011)", _check_randomized_svd),
        ("6. Eckart-Young-Mirsky", _check_eckart_young),
        ("7. Exact Integer Break-Even", _check_break_even),
        ("8. 2D-DCT Orthonormality", _check_dct_orthonormality),
        ("9. BT.601 + CKZ1 CRC32 Codec", _check_color_and_ckz1),
    ]

    all_ok = True
    print("ChitraKala - Mathematical Theorem Verification")
    print("=" * 74)
    for name, fn in checks:
        ok, detail = fn()
        all_ok = all_ok and ok
        print(f"[{'PASS' if ok else 'FAIL'}] {name:<32} {detail}")
    print("=" * 74)

    if args.export_figures:
        _export_figures(Path(__file__).resolve().parent / "figures_out")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
