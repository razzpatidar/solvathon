"""SVD algorithms: LAPACK Golub-Reinsch, two-sided Power Iteration (CGS2), & Randomized SVD.

Traces: REQ-MATH-001, REQ-MATH-002, REQ-MATH-003, REQ-MATH-004, DERIVED-MATH-001
"""
from __future__ import annotations

import math
import numpy as np

from .codec import pack_ckz
from .types import EckartYoungRow, PowerIterResult, RandomizedSVDResult, StorageReport, SVDResult


def svd_fast(matrix: np.ndarray) -> SVDResult:
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError(f"Expected non-empty 2D matrix, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Input matrix contains non-finite values")

    U, S, Vt = np.linalg.svd(arr, full_matrices=False)
    r = int(S.shape[0])
    s_sq = S * S
    total_energy = float(np.sum(s_sq))
    energy_cumsum = np.clip(np.cumsum(s_sq) / total_energy, 0.0, 1.0) if total_energy > 0.0 else np.zeros(r)

    tail_sq_sum = np.zeros(r + 1, dtype=np.float64)
    tail_sq_sum[:r] = np.cumsum(s_sq[::-1])[::-1]

    return SVDResult(
        U=U, S=S, Vt=Vt,
        energy_cumsum=energy_cumsum,
        tail_sq_sum=tail_sq_sum,
        m=arr.shape[0], n=arr.shape[1], rank=r,
    )


def reconstruct_rank_k(res: SVDResult, k: int) -> tuple[np.ndarray, np.ndarray]:
    kk = int(np.clip(k, 0, res.rank))
    if kk == 0:
        raw = np.zeros((res.m, res.n), dtype=np.float64)
        return raw, raw.astype(np.uint8)
    raw = (res.U[:, :kk] * res.S[:kk]) @ res.Vt[:kk, :]
    return raw, np.clip(np.rint(raw), 0.0, 255.0).astype(np.uint8)


def rank_one_layer(res: SVDResult, mode_index_1based: int) -> np.ndarray:
    idx = int(np.clip(mode_index_1based, 1, res.rank)) - 1
    return res.S[idx] * np.outer(res.U[:, idx], res.Vt[idx, :])


def break_even_max_k(m: int, n: int) -> int:
    """Largest integer k with exact strict inequality k * (m + n + 1) < m * n."""
    return 0 if (m <= 0 or n <= 0) else max(0, (m * n - 1) // (m + n + 1))


def _cgs2_project(vec: np.ndarray, basis_cols: np.ndarray) -> np.ndarray:
    """Two-pass classical Gram-Schmidt (Kahan-Parlett) to preserve orthogonality near eps."""
    if basis_cols.shape[1] == 0:
        return vec
    out = vec - basis_cols @ (basis_cols.T @ vec)
    return out - basis_cols @ (basis_cols.T @ out)


def svd_power_iteration(
    matrix: np.ndarray,
    k: int,
    tol: float = 1e-10,
    max_iter: int = 500,
    seed: int = 42,
) -> PowerIterResult:
    """Two-sided Power Iteration with CGS2 re-orthogonalization and deflation.

    Avoids explicitly forming A^T A (which would square kappa(A)).
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError("Expected finite 2D matrix")
    if tol <= 0.0 or max_iter < 1:
        raise ValueError("tol must be > 0 and max_iter >= 1")

    m, n = arr.shape
    kk = int(np.clip(k, 1, min(m, n)))
    rng = np.random.default_rng(seed)
    a_def = arr.copy()

    U_out = np.zeros((m, kk), dtype=np.float64)
    S_out = np.zeros(kk, dtype=np.float64)
    Vt_out = np.zeros((kk, n), dtype=np.float64)
    V_out = np.zeros((n, kk), dtype=np.float64)

    iters_list: list[int] = []
    residuals_list: list[tuple[float, ...]] = []
    converged_list: list[bool] = []
    zero_eps = 1e-14 * max(1.0, float(np.linalg.norm(arr, ord="fro")))

    for mode in range(kk):
        v_prev_basis = V_out[:, :mode]
        u_prev_basis = U_out[:, :mode]

        v = _cgs2_project(rng.standard_normal(n), v_prev_basis)
        v_norm = float(np.linalg.norm(v))
        if v_norm <= 1e-14:
            e = np.zeros(n, dtype=np.float64)
            e[mode % n] = 1.0
            v = _cgs2_project(e, v_prev_basis)
            v_norm = float(np.linalg.norm(v))
        v = v / max(v_norm, 1e-15)

        mode_res: list[float] = []
        converged = False
        iters_done = 0
        sigma = 0.0
        u = np.zeros(m, dtype=np.float64)

        for it in range(1, max_iter + 1):
            iters_done = it
            u_raw = _cgs2_project(a_def @ v, u_prev_basis)
            u_norm = float(np.linalg.norm(u_raw))
            if u_norm <= zero_eps:
                sigma = 0.0
                mode_res.append(0.0)
                converged = True
                break
            u = u_raw / u_norm

            v_raw = _cgs2_project(a_def.T @ u, v_prev_basis)
            v_next_norm = float(np.linalg.norm(v_raw))
            if v_next_norm <= zero_eps:
                sigma = 0.0
                mode_res.append(0.0)
                converged = True
                break
            v_next = v_raw / v_next_norm

            sign_align = 1.0 if float(np.dot(v, v_next)) >= 0.0 else -1.0
            diff = float(np.linalg.norm(v_next - sign_align * v))
            v = v_next
            sigma = v_next_norm
            mode_res.append(diff)
            if diff < tol:
                converged = True
                break

        if sigma > zero_eps:
            av = _cgs2_project(a_def @ v, u_prev_basis)
            sigma = float(np.linalg.norm(av))
            if sigma > zero_eps:
                u = av / sigma
                if u[int(np.argmax(np.abs(u)))] < 0.0:
                    u, v = -u, -v
                a_def -= sigma * np.outer(u, v)
            else:
                sigma = 0.0
                u = np.zeros(m, dtype=np.float64)

        U_out[:, mode] = u
        S_out[mode] = sigma
        V_out[:, mode] = v
        Vt_out[mode, :] = v
        iters_list.append(iters_done)
        residuals_list.append(tuple(mode_res))
        converged_list.append(converged)

    return PowerIterResult(
        U=U_out, S=S_out, Vt=Vt_out,
        iters_per_mode=tuple(iters_list),
        residuals_per_mode=tuple(residuals_list),
        converged_per_mode=tuple(converged_list),
    )


def svd_randomized(
    matrix: np.ndarray,
    k: int,
    oversample: int = 10,
    power_iters: int = 2,
    seed: int = 42,
) -> RandomizedSVDResult:
    """Halko-Martinsson-Tropp (2011) randomized truncated SVD in O(mn(k + p))."""
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or not np.all(np.isfinite(arr)):
        raise ValueError("Expected finite 2D matrix")
    m, n = arr.shape
    max_r = min(m, n)
    kk = int(np.clip(k, 1, max_r))
    ell = min(max_r, kk + max(0, int(oversample)))

    rng = np.random.default_rng(seed)
    omega = rng.standard_normal((n, ell))
    q, _ = np.linalg.qr(arr @ omega, mode="reduced")

    # Stabilized subspace iterations sharpen singular-value decay for natural images.
    for _ in range(max(0, int(power_iters))):
        z, _ = np.linalg.qr(arr.T @ q, mode="reduced")
        q, _ = np.linalg.qr(arr @ z, mode="reduced")

    b = q.T @ arr
    u_hat, s_full, vt_full = np.linalg.svd(b, full_matrices=False)
    u = q @ u_hat[:, :kk]
    return RandomizedSVDResult(
        U=u,
        S=s_full[:kk],
        Vt=vt_full[:kk, :],
        oversample=ell - kk,
        power_iters=max(0, int(power_iters)),
    )


def eckart_young_table(
    orig_f64: np.ndarray,
    res: SVDResult,
    ks: list[int] | tuple[int, ...],
    seed: int = 0,
) -> list[EckartYoungRow]:
    orig = np.asarray(orig_f64, dtype=np.float64)
    orig_u8 = np.clip(np.rint(orig), 0.0, 255.0)
    rng = np.random.default_rng(seed)
    scale = max(1.0, float(res.S[0]) if res.rank > 0 else 1.0)
    tol = 1e-8 * scale * math.sqrt(max(res.m, res.n))

    rows: list[EckartYoungRow] = []
    for kk in sorted({int(np.clip(x, 1, res.rank)) for x in ks}):
        ak_raw, ak_clip = reconstruct_rank_k(res, kk)
        err = orig - ak_raw
        frob_actual = float(np.linalg.norm(err, ord="fro"))
        spec_actual = float(np.linalg.norm(err, ord=2))
        frob_theory = math.sqrt(float(res.tail_sq_sum[kk]))
        spec_theory = float(res.S[kk]) if kk < res.rank else 0.0
        frob_gap = abs(frob_actual - frob_theory)
        frob_clip = float(np.linalg.norm(orig_u8 - ak_clip.astype(np.float64), ord="fro"))

        q, _ = np.linalg.qr(rng.standard_normal((res.m, kk)), mode="reduced")
        rand_frob = float(np.linalg.norm(orig - q @ (q.T @ orig), ord="fro"))

        rows.append(
            EckartYoungRow(
                k=kk,
                frob_theory=frob_theory,
                frob_actual_raw=frob_actual,
                frob_gap=frob_gap,
                spec_theory=spec_theory,
                spec_actual_raw=spec_actual,
                frob_clipped=frob_clip,
                random_baseline_frob=rand_frob,
                energy_pct=float(res.energy_cumsum[kk - 1] * 100.0) if res.rank > 0 else 0.0,
                verified=frob_gap <= tol and abs(spec_actual - spec_theory) <= tol and frob_actual <= rand_frob + tol,
            )
        )
    return rows


def solve_optimal_k(
    results: list[SVDResult] | tuple[SVDResult, ...],
    m: int,
    n: int,
    mode: str,
    target: float,
    bits: int = 8,
    color_mode: str = "RGB",
) -> int:
    """O(log r) optimal-rank search for energy %, PSNR, param CR, or exact CKZ1 byte budget."""
    if not results:
        raise ValueError("results cannot be empty")
    max_rank = min(res.rank for res in results)
    channels = len(results)
    pixels = m * n

    match mode:
        case "energy_pct":
            frac = float(np.clip(target, 0.0, 100.0)) / 100.0
            mean_e = np.mean([r.energy_cumsum[:max_rank] for r in results], axis=0)
            idx = int(np.searchsorted(mean_e, frac, side="left"))
            return int(np.clip(idx + 1, 1, max_rank))

        case "psnr_db":
            mse_curve = np.mean([r.tail_sq_sum[1:max_rank + 1] / pixels for r in results], axis=0)
            mse_limit = (255.0 * 255.0) / (10.0 ** (float(target) / 10.0))
            hits = np.flatnonzero(mse_curve <= mse_limit)
            return int(hits[0] + 1) if hits.size else max_rank

        case "param_cr":
            if target <= 0.0:
                return max_rank
            k_est = int(math.floor((channels * m * n) / (target * channels * (m + n + 1))))
            return int(np.clip(k_est, 1, max_rank))

        case "max_kb":
            limit = int(max(1.0, float(target) * 1024.0))
            lo, hi = 1, max_rank
            best = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                sz = len(pack_ckz(results, [mid] * channels, bits=bits, color_mode=color_mode))
                if sz <= limit:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            return best

        case _:
            raise ValueError(f"Unsupported Auto-k mode: {mode!r}")


def storage_accounting(
    m: int,
    n: int,
    k_list: list[int] | tuple[int, ...],
    encoded_bytes: int | None = None,
) -> StorageReport:
    channels = len(k_list)
    k_tuple = tuple(int(k) for k in k_list)
    param_orig = channels * m * n
    param_svd = sum(k * (m + n + 1) for k in k_tuple)
    param_cr = float(param_orig / param_svd) if param_svd > 0 else math.inf

    if encoded_bytes is not None and encoded_bytes > 0:
        real_cr: float | None = float(param_orig / encoded_bytes)
        bpp: float | None = float((encoded_bytes * 8.0) / max(1, m * n))
    else:
        real_cr = None
        bpp = None

    return StorageReport(
        m=m, n=n, channels=channels, k_list=k_tuple,
        raw_uint8_bytes=param_orig,
        param_orig=param_orig, param_svd=param_svd, param_cr=param_cr,
        break_even_k=break_even_max_k(m, n),
        float32_bytes=param_svd * 4, float16_bytes=param_svd * 2,
        encoded_bytes=encoded_bytes, real_cr=real_cr, bpp=bpp,
        is_expanding=param_svd >= param_orig,
    )
