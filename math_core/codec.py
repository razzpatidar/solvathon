"""ChitraKala CKZ1 binary container codec (per-mode symmetric quantization + CRC32 + bounded zlib).

Layout:
  [0..12)   Header: <4sBBHHBB  (magic="CKZ1", version=1, mode, height, width, channels, bits)
  [12..+2C) Ranks:  <C*H       (per-channel k_c as uint16)
  [+4)      CRC32:  <I         (crc32 of uncompressed payload)
  [...]     Body:   zlib level-9 stream of per-channel:
                      S[:k]       float32[k]
                      u_scales    float32[k]  (max |u_i|)
                      v_scales    float32[k]  (max |v_i|)
                      u_quant     int8/int16[m, k]
                      v_quant     int8/int16[k, n]

Zero pickle, zero ZIP parser surface, bounded streaming inflate against zip bombs.
Traces: REQ-CODEC-001, SEC-CODEC-001
"""
from __future__ import annotations

import struct
import zlib
import numpy as np

from .types import CKZDecodeResult, CodecHeader, ColorMode, SVDResult

CKZ_MAGIC = b"CKZ1"
CKZ_VERSION = 1
MAX_ARCHIVE_BYTES = 64 * 1024 * 1024
MAX_PAYLOAD_BYTES = 128 * 1024 * 1024
MAX_CODEC_DIM = 2048

_HDR = struct.Struct("<4sBBHHBB")
_CRC = struct.Struct("<I")
_MODE_TO_CODE: dict[str, int] = {"GRAY": 0, "RGB": 1, "YCBCR": 2}
_CODE_TO_MODE: dict[int, ColorMode] = {0: "GRAY", 1: "RGB", 2: "YCBCR"}


class CodecValidationError(ValueError):
    """Raised when a CKZ1 archive fails structural, bounds, or CRC32 validation."""


def _quantize_axes(mat: np.ndarray, axis: int, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-vector symmetric quantization around zero (preserves sparse/peaked singular vectors)."""
    qmax = 127.0 if bits == 8 else 32767.0
    dtype = np.int8 if bits == 8 else np.int16
    scales = np.max(np.abs(mat), axis=axis).astype(np.float32)
    safe = np.where(scales > 0.0, scales, 1.0).astype(np.float64)
    denom = safe[np.newaxis, :] if axis == 0 else safe[:, np.newaxis]
    quant = np.clip(np.rint((mat / denom) * qmax), -qmax, qmax).astype(dtype)
    return quant, scales


def _dequantize_axes(quant: np.ndarray, scales: np.ndarray, axis: int, bits: int) -> np.ndarray:
    qmax = 127.0 if bits == 8 else 32767.0
    mul = scales.astype(np.float64)
    factor = mul[np.newaxis, :] if axis == 0 else mul[:, np.newaxis]
    return (quant.astype(np.float64) / qmax) * factor


def _expected_payload_bytes(m: int, n: int, k_list: tuple[int, ...], bits: int) -> int:
    elem = 1 if bits == 8 else 2
    total = 0
    for kk in k_list:
        total += kk * 4 * 3  # S, u_scales, v_scales (float32)
        total += (m * kk + kk * n) * elem
    return total


def pack_ckz(
    results: list[SVDResult] | tuple[SVDResult, ...],
    k_list: list[int] | tuple[int, ...],
    bits: int = 8,
    color_mode: str = "RGB",
) -> bytes:
    if bits not in (8, 16):
        raise ValueError(f"Quantization bit depth must be 8 or 16, got {bits}")
    if len(results) != len(k_list) or len(results) not in (1, 3):
        raise ValueError("Expected 1 or 3 channels with matching k_list")
    mode_key = color_mode.upper()
    if mode_key not in _MODE_TO_CODE:
        raise ValueError(f"Unknown color mode: {color_mode!r}")

    m, n = results[0].m, results[0].n
    if not (1 <= m <= MAX_CODEC_DIM and 1 <= n <= MAX_CODEC_DIM):
        raise ValueError(f"Dimensions ({m}, {n}) exceed codec limit {MAX_CODEC_DIM}")

    ranks: list[int] = []
    chunks: list[bytes] = []
    for res, raw_k in zip(results, k_list):
        if res.m != m or res.n != n:
            raise ValueError("All channel SVDResult dimensions must match")
        kk = int(np.clip(raw_k, 1, res.rank))
        ranks.append(kk)
        u_q, u_sc = _quantize_axes(res.U[:, :kk], axis=0, bits=bits)
        v_q, v_sc = _quantize_axes(res.Vt[:kk, :], axis=1, bits=bits)
        chunks.append(np.ascontiguousarray(res.S[:kk], dtype="<f4").tobytes())
        chunks.append(np.ascontiguousarray(u_sc, dtype="<f4").tobytes())
        chunks.append(np.ascontiguousarray(v_sc, dtype="<f4").tobytes())
        q_dtype = "<i1" if bits == 8 else "<i2"
        chunks.append(np.ascontiguousarray(u_q, dtype=q_dtype).tobytes())
        chunks.append(np.ascontiguousarray(v_q, dtype=q_dtype).tobytes())

    payload = b"".join(chunks)
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    compressed = zlib.compress(payload, level=9)

    header = _HDR.pack(CKZ_MAGIC, CKZ_VERSION, _MODE_TO_CODE[mode_key], m, n, len(ranks), bits)
    rank_bytes = struct.pack(f"<{len(ranks)}H", *ranks)
    return header + rank_bytes + _CRC.pack(crc) + compressed


def inspect_ckz_header(blob: bytes) -> CodecHeader:
    """Validate and parse CKZ1 header without inflating compressed body."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise CodecValidationError("Archive must be bytes-like")
    size = len(blob)
    if size < _HDR.size + 2 + _CRC.size or size > MAX_ARCHIVE_BYTES:
        raise CodecValidationError(f"Archive size out of bounds (max {MAX_ARCHIVE_BYTES} bytes)")

    magic, version, mode_code, m, n, channels, bits = _HDR.unpack_from(blob, 0)
    if magic != CKZ_MAGIC:
        raise CodecValidationError("Invalid CKZ1 magic signature")
    if version != CKZ_VERSION:
        raise CodecValidationError(f"Unsupported CKZ version: {version}")
    if mode_code not in _CODE_TO_MODE:
        raise CodecValidationError(f"Unknown color mode code: {mode_code}")
    if not (1 <= m <= MAX_CODEC_DIM and 1 <= n <= MAX_CODEC_DIM):
        raise CodecValidationError(f"Dimensions out of bounds (1..{MAX_CODEC_DIM})")
    if channels not in (1, 3):
        raise CodecValidationError("Channel count must be 1 or 3")
    if bits not in (8, 16):
        raise CodecValidationError("Quantization bits must be 8 or 16")
    if (mode_code == 0 and channels != 1) or (mode_code != 0 and channels != 3):
        raise CodecValidationError("Color mode does not match channel count")

    rank_fmt = f"<{channels}H"
    rank_size = struct.calcsize(rank_fmt)
    hdr_end = _HDR.size + rank_size + _CRC.size
    if size < hdr_end:
        raise CodecValidationError("Truncated CKZ1 header")

    k_list = tuple(int(k) for k in struct.unpack_from(rank_fmt, blob, _HDR.size))
    max_r = min(m, n)
    if any(k < 1 or k > max_r for k in k_list):
        raise CodecValidationError(f"Channel rank out of bounds (1..{max_r})")

    (crc,) = _CRC.unpack_from(blob, _HDR.size + rank_size)
    expected_payload = _expected_payload_bytes(m, n, k_list, bits)
    if expected_payload > MAX_PAYLOAD_BYTES:
        raise CodecValidationError("Declared payload exceeds safety limit")

    return CodecHeader(
        magic="CKZ1",
        version=version,
        color_mode=_CODE_TO_MODE[mode_code],
        m=m,
        n=n,
        channels=channels,
        bits=bits,
        k_list=k_list,
        crc32=int(crc),
        header_bytes=hdr_end,
        payload_raw_bytes=expected_payload,
        total_bytes=size,
    )


def unpack_ckz(blob: bytes) -> CKZDecodeResult:
    """Fail-closed streaming CKZ1 decoder with CRC32 and exact length checks."""
    hdr = inspect_ckz_header(blob)
    compressed = memoryview(blob)[hdr.header_bytes:]

    decompressor = zlib.decompressobj()
    try:
        payload = decompressor.decompress(compressed, max_length=hdr.payload_raw_bytes + 1)
        tail = decompressor.flush(1)
    except zlib.error as exc:
        raise CodecValidationError("Corrupt zlib stream in CKZ1 archive") from exc

    if tail or len(payload) != hdr.payload_raw_bytes or not decompressor.eof or decompressor.unused_data:
        raise CodecValidationError("CKZ1 payload length mismatch or trailing garbage")

    actual_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if actual_crc != hdr.crc32:
        raise CodecValidationError("CKZ1 CRC32 checksum mismatch (file corrupted or modified)")

    q_dtype = np.dtype("<i1" if hdr.bits == 8 else "<i2")
    elem = q_dtype.itemsize
    mv = memoryview(payload)
    offset = 0

    raw_channels: list[np.ndarray] = []
    clipped_channels: list[np.ndarray] = []
    for kk in hdr.k_list:
        s_len = kk * 4
        s = np.frombuffer(mv, dtype="<f4", count=kk, offset=offset).astype(np.float64)
        offset += s_len
        u_sc = np.frombuffer(mv, dtype="<f4", count=kk, offset=offset)
        offset += s_len
        v_sc = np.frombuffer(mv, dtype="<f4", count=kk, offset=offset)
        offset += s_len

        u_bytes = hdr.m * kk * elem
        u_q = np.frombuffer(mv, dtype=q_dtype, count=hdr.m * kk, offset=offset).reshape(hdr.m, kk)
        offset += u_bytes
        v_bytes = kk * hdr.n * elem
        v_q = np.frombuffer(mv, dtype=q_dtype, count=kk * hdr.n, offset=offset).reshape(kk, hdr.n)
        offset += v_bytes

        if not (np.all(np.isfinite(s)) and np.all(np.isfinite(u_sc)) and np.all(np.isfinite(v_sc))):
            raise CodecValidationError("CKZ1 contains non-finite scale or singular value")
        if np.any(s < 0.0) or np.any(u_sc < 0.0) or np.any(v_sc < 0.0):
            raise CodecValidationError("CKZ1 contains negative scale or singular value")

        u_rec = _dequantize_axes(u_q, u_sc, axis=0, bits=hdr.bits)
        v_rec = _dequantize_axes(v_q, v_sc, axis=1, bits=hdr.bits)
        raw = (u_rec * s) @ v_rec
        if not np.all(np.isfinite(raw)):
            raise CodecValidationError("Decoded matrix contains non-finite values")
        raw_channels.append(raw)
        clipped_channels.append(np.clip(np.rint(raw), 0.0, 255.0).astype(np.uint8))

    return CKZDecodeResult(
        header=hdr,
        raw_channels=tuple(raw_channels),
        clipped_channels=tuple(clipped_channels),
    )
