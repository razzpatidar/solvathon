"""Explicit orthonormal 2D-DCT (C = D B D^T), zigzag+zlib coding, and real JPEG baseline.

Traces: REQ-MATH-005
"""
from __future__ import annotations

from functools import lru_cache
import io
import struct
import zlib
import numpy as np
from PIL import Image

from .codec import pack_ckz, unpack_ckz
from .metrics import bits_per_pixel, psnr, ssim
from .types import DCTResult, SVDResult

# ISO/IEC 10918-1 Annex K Table K.1 (Luminance) & Table K.2 (Chrominance) at Q=50.
JPEG_LUMINANCE_Q50 = np.array(
    [
        [16, 11, 10, 16, 24, 40, 51, 61],
        [12, 12, 14, 19, 26, 58, 60, 55],
        [14, 13, 16, 24, 40, 57, 69, 56],
        [14, 17, 22, 29, 51, 87, 80, 62],
        [18, 22, 37, 56, 68, 109, 103, 77],
        [24, 35, 55, 64, 81, 104, 113, 92],
        [49, 64, 78, 87, 103, 121, 120, 101],
        [72, 92, 95, 98, 112, 100, 103, 99],
    ],
    dtype=np.float64,
)
JPEG_CHROMA_Q50 = np.array(
    [
        [17, 18, 24, 47, 99, 99, 99, 99],
        [18, 21, 26, 66, 99, 99, 99, 99],
        [24, 26, 56, 99, 99, 99, 99, 99],
        [47, 66, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
        [99, 99, 99, 99, 99, 99, 99, 99],
    ],
    dtype=np.float64,
)
JPEG_LUMINANCE_Q50.setflags(write=False)
JPEG_CHROMA_Q50.setflags(write=False)


@lru_cache(maxsize=8)
def build_dct_matrix(n: int = 8) -> np.ndarray:
    """Exact orthonormal DCT-II matrix D satisfying D^T D = I."""
    if n < 1:
        raise ValueError("Block size n must be >= 1")
    d = np.empty((n, n), dtype=np.float64)
    cols = np.arange(n, dtype=np.float64)
    s0, s1 = np.sqrt(1.0 / n), np.sqrt(2.0 / n)
    for row in range(n):
        d[row, :] = (s0 if row == 0 else s1) * np.cos(((2.0 * cols + 1.0) * row * np.pi) / (2.0 * n))
    d.setflags(write=False)
    return d


@lru_cache(maxsize=8)
def dct_basis_tiles(n: int = 8) -> np.ndarray:
    d = build_dct_matrix(n)
    tiles = np.einsum("ui,vj->uvij", d, d).reshape(n * n, n, n).copy()
    tiles.setflags(write=False)
    return tiles


@lru_cache(maxsize=8)
def _zigzag_flat_indices(n: int = 8) -> np.ndarray:
    coords: list[int] = []
    for s in range(2 * n - 1):
        diag = [(r, s - r) for r in range(max(0, s - n + 1), min(n, s + 1))]
        if s % 2 == 0:
            diag.reverse()
        coords.extend(r * n + c for r, c in diag)
    idx = np.array(coords, dtype=np.intp)
    idx.setflags(write=False)
    return idx


def pad_to_block(arr: np.ndarray, block_size: int = 8) -> np.ndarray:
    if block_size < 1:
        raise ValueError("block_size must be >= 1")
    h, w = arr.shape[:2]
    pad_h = (block_size - (h % block_size)) % block_size
    pad_w = (block_size - (w % block_size)) % block_size
    if pad_h == 0 and pad_w == 0:
        return arr.copy()
    if arr.ndim == 2:
        return np.pad(arr, ((0, pad_h), (0, pad_w)), mode="edge")
    if arr.ndim == 3:
        return np.pad(arr, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")
    raise ValueError(f"Expected 2D or 3D array, got ndim={arr.ndim}")


def crop_from_block(arr: np.ndarray, orig_shape: tuple[int, ...]) -> np.ndarray:
    h, w = orig_shape[:2]
    return arr[:h, :w].copy() if arr.ndim == 2 else arr[:h, :w, :].copy()


def scale_jpeg_quant_matrix(quality: int, base_q: np.ndarray = JPEG_LUMINANCE_Q50) -> np.ndarray:
    q = int(np.clip(quality, 1, 100))
    scale = 5000.0 / q if q < 50 else 200.0 - 2.0 * q
    return np.clip(np.floor((base_q * scale + 50.0) / 100.0), 1.0, 255.0)


def _transform_plane(plane_f64: np.ndarray, d_mat: np.ndarray) -> np.ndarray:
    h, w = plane_f64.shape
    n = d_mat.shape[0]
    blocks = plane_f64.reshape(h // n, n, w // n, n).transpose(0, 2, 1, 3)
    return np.einsum("ij,abjk,lk->abil", d_mat, blocks, d_mat)


def _inverse_plane(coeffs: np.ndarray, d_mat: np.ndarray) -> np.ndarray:
    nb_h, nb_w, n, _ = coeffs.shape
    blocks = np.einsum("ji,abjk,kl->abil", d_mat, coeffs, d_mat)
    return blocks.transpose(0, 2, 1, 3).reshape(nb_h * n, nb_w * n)


def _compress_zigzag_bytes(q_planes: list[np.ndarray], n: int, header_tag: int) -> int:
    zz = _zigzag_flat_indices(n)
    raw_chunks = [struct.pack("<BHHB", len(q_planes), q_planes[0].shape[0], q_planes[0].shape[1], header_tag)]
    for qp in q_planes:
        flat_zz = qp.reshape(-1, n * n)[:, zz]
        # Transpose across blocks groups identical frequency bands (AC zeros become contiguous).
        raw_chunks.append(np.ascontiguousarray(flat_zz.T, dtype="<i2").tobytes())
    return 10 + len(zlib.compress(b"".join(raw_chunks), level=9))


def real_jpeg_baseline(img_u8: np.ndarray, quality: int = 50) -> tuple[np.ndarray, int]:
    """Encode/decode via Pillow's libjpeg (DCT + quantization + Huffman/RLE) for benchmark comparison."""
    q = int(np.clip(quality, 1, 95))
    mode = "L" if img_u8.ndim == 2 else "RGB"
    buf = io.BytesIO()
    Image.fromarray(img_u8, mode=mode).save(buf, format="JPEG", quality=q, optimize=True)
    data = buf.getvalue()
    with Image.open(io.BytesIO(data)) as decoded:
        arr = np.asarray(decoded.convert(mode), dtype=np.uint8).copy()
    return arr, len(data)


def block_dct_compress(
    arr: np.ndarray,
    quality: int = 50,
    mode: str = "jpeg_quant",
    keep_coeffs: int = 16,
    block_size: int = 8,
    use_chroma_table: bool = False,
) -> DCTResult:
    src = np.asarray(arr, dtype=np.float64)
    if src.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {src.shape}")
    orig_h, orig_w = src.shape[:2]
    d_mat = build_dct_matrix(block_size)

    match mode:
        case "jpeg_quant":
            if block_size != 8:
                raise ValueError("jpeg_quant mode requires block_size=8")
            q_lum = scale_jpeg_quant_matrix(quality, JPEG_LUMINANCE_Q50)
            q_chr = scale_jpeg_quant_matrix(quality, JPEG_CHROMA_Q50) if use_chroma_table else q_lum
            param_value = int(np.clip(quality, 1, 100))
        case "low_freq":
            zz = _zigzag_flat_indices(block_size)
            k_keep = int(np.clip(keep_coeffs, 1, block_size * block_size))
            mask = np.zeros(block_size * block_size, dtype=np.float64)
            mask[zz[:k_keep]] = 1.0
            mask = mask.reshape(block_size, block_size)
            param_value = k_keep
        case "exact":
            param_value = block_size * block_size
        case _:
            raise ValueError(f"Unsupported DCT mode: {mode!r}")

    planes_in = [src] if src.ndim == 2 else [src[:, :, c] for c in range(src.shape[2])]
    planes_out: list[np.ndarray] = []
    q_payload: list[np.ndarray] = []
    nonzero_total = 0
    coeff_total = 0

    for c_idx, plane in enumerate(planes_in):
        coeffs = _transform_plane(pad_to_block(plane, block_size) - 128.0, d_mat)
        coeff_total += int(coeffs.size)
        if mode == "jpeg_quant":
            q_mat = q_lum if c_idx == 0 else q_chr
            q_int = np.rint(coeffs / q_mat).astype(np.int16)
            nonzero_total += int(np.count_nonzero(q_int))
            q_payload.append(q_int)
            deq = q_int.astype(np.float64) * q_mat
        elif mode == "low_freq":
            masked = coeffs * mask
            nonzero_total += int(np.count_nonzero(masked))
            q_payload.append(np.rint(masked).astype(np.int16))
            deq = masked
        else:
            nonzero_total += int(np.count_nonzero(coeffs))
            q_payload.append(np.rint(coeffs).astype(np.int16))
            deq = coeffs

        recon_padded = _inverse_plane(deq, d_mat) + 128.0
        planes_out.append(crop_from_block(recon_padded, (orig_h, orig_w)))

    recon_raw = planes_out[0] if src.ndim == 2 else np.stack(planes_out, axis=2)
    recon_clipped = np.clip(np.rint(recon_raw), 0.0, 255.0).astype(np.uint8)
    enc_bytes = _compress_zigzag_bytes(q_payload, block_size, param_value)

    return DCTResult(
        reconstructed_raw=recon_raw,
        reconstructed_clipped=recon_clipped,
        nonzero_coeffs=nonzero_total,
        total_coeffs=coeff_total,
        nz_ratio=float(nonzero_total / max(1, coeff_total)),
        encoded_bytes=enc_bytes,
        bpp=bits_per_pixel(enc_bytes, orig_h, orig_w),
        mode=mode,
        param_value=param_value,
    )


def rate_distortion_sweep(
    gray_u8: np.ndarray,
    svd_gray: SVDResult,
) -> dict[str, dict[str, list[float]]]:
    """Three-way RD sweep: CKZ1 SVD vs 8x8 Block DCT (band-grouped zlib) vs Real libjpeg."""
    m, n = gray_u8.shape
    raw_bytes = float(m * n)
    r = svd_gray.rank

    svd_ks = sorted(
        {
            max(1, min(r, k))
            for k in (1, 2, 4, 8, 12, 20, 32, r // 6, r // 4, r // 3, r // 2)
            if 1 <= k <= r
        }
    )
    svd_bpp, svd_cr, svd_psnr, svd_ssim = [], [], [], []
    for kk in svd_ks:
        blob = pack_ckz([svd_gray], [kk], bits=8, color_mode="GRAY")
        rec = unpack_ckz(blob).clipped_channels[0]
        nbytes = len(blob)
        svd_bpp.append(bits_per_pixel(nbytes, m, n))
        svd_cr.append(raw_bytes / max(1, nbytes))
        pv = psnr(gray_u8, rec)
        svd_psnr.append(60.0 if not np.isfinite(pv) else pv)
        svd_ssim.append(ssim(gray_u8, rec))

    # Precompute forward DCT once across all quality levels.
    d_mat = build_dct_matrix(8)
    padded_coeffs = _transform_plane(pad_to_block(gray_u8.astype(np.float64), 8) - 128.0, d_mat)
    dct_qs = [5, 10, 18, 28, 40, 55, 70, 82, 92, 95]

    dct_bpp, dct_cr, dct_psnr, dct_ssim = [], [], [], []
    jpg_bpp, jpg_cr, jpg_psnr, jpg_ssim = [], [], [], []
    for q in dct_qs:
        q_mat = scale_jpeg_quant_matrix(q, JPEG_LUMINANCE_Q50)
        q_int = np.rint(padded_coeffs / q_mat).astype(np.int16)
        nbytes = _compress_zigzag_bytes([q_int], 8, q)
        rec_p = _inverse_plane(q_int.astype(np.float64) * q_mat, d_mat) + 128.0
        rec = np.clip(np.rint(crop_from_block(rec_p, (m, n))), 0.0, 255.0).astype(np.uint8)
        dct_bpp.append(bits_per_pixel(nbytes, m, n))
        dct_cr.append(raw_bytes / max(1, nbytes))
        pv = psnr(gray_u8, rec)
        dct_psnr.append(60.0 if not np.isfinite(pv) else pv)
        dct_ssim.append(ssim(gray_u8, rec))

        jpg_rec, jpg_len = real_jpeg_baseline(gray_u8, quality=q)
        jpg_bpp.append(bits_per_pixel(jpg_len, m, n))
        jpg_cr.append(raw_bytes / max(1, jpg_len))
        jpv = psnr(gray_u8, jpg_rec)
        jpg_psnr.append(60.0 if not np.isfinite(jpv) else jpv)
        jpg_ssim.append(ssim(gray_u8, jpg_rec))

    def _sort(bpp: list[float], cr: list[float], p: list[float], s: list[float], labels: list[int]) -> dict[str, list[float]]:
        order = np.argsort(bpp)
        return {
            "bpp": [bpp[i] for i in order],
            "cr": [cr[i] for i in order],
            "psnr": [p[i] for i in order],
            "ssim": [s[i] for i in order],
            "param": [float(labels[i]) for i in order],
        }

    return {
        "svd": _sort(svd_bpp, svd_cr, svd_psnr, svd_ssim, svd_ks),
        "dct": _sort(dct_bpp, dct_cr, dct_psnr, dct_ssim, dct_qs),
        "jpeg": _sort(jpg_bpp, jpg_cr, jpg_psnr, jpg_ssim, dct_qs),
    }
