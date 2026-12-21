from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np

ColorMode = Literal["GRAY", "RGB", "YCBCR"]


@dataclass(frozen=True, slots=True)
class ImageBundle:
    name: str
    source_label: str
    rgb: np.ndarray
    gray: np.ndarray
    sha256: str
    original_size: tuple[int, int]


@dataclass(frozen=True, slots=True)
class SVDResult:
    U: np.ndarray
    S: np.ndarray
    Vt: np.ndarray
    energy_cumsum: np.ndarray
    tail_sq_sum: np.ndarray
    m: int
    n: int
    rank: int


@dataclass(frozen=True, slots=True)
class PowerIterResult:
    U: np.ndarray
    S: np.ndarray
    Vt: np.ndarray
    iters_per_mode: tuple[int, ...]
    residuals_per_mode: tuple[tuple[float, ...], ...]
    converged_per_mode: tuple[bool, ...]


@dataclass(frozen=True, slots=True)
class RandomizedSVDResult:
    U: np.ndarray
    S: np.ndarray
    Vt: np.ndarray
    oversample: int
    power_iters: int


@dataclass(frozen=True, slots=True)
class EckartYoungRow:
    k: int
    frob_theory: float
    frob_actual_raw: float
    frob_gap: float
    spec_theory: float
    spec_actual_raw: float
    frob_clipped: float
    random_baseline_frob: float
    energy_pct: float
    verified: bool


@dataclass(frozen=True, slots=True)
class ImageMetrics:
    mse: float
    rmse: float
    psnr: float
    ssim: float
    max_abs_err: float


@dataclass(frozen=True, slots=True)
class SVDNormCheck:
    domain: str
    frob_actual: float
    frob_theory: float
    frob_gap: float
    spec_actual: float
    spec_theory: float
    energy_retained: float


@dataclass(frozen=True, slots=True)
class StorageReport:
    m: int
    n: int
    channels: int
    k_list: tuple[int, ...]
    raw_uint8_bytes: int
    param_orig: int
    param_svd: int
    param_cr: float
    break_even_k: int
    float32_bytes: int
    float16_bytes: int
    encoded_bytes: int | None
    real_cr: float | None
    bpp: float | None
    is_expanding: bool


@dataclass(frozen=True, slots=True)
class CodecHeader:
    magic: str
    version: int
    color_mode: ColorMode
    m: int
    n: int
    channels: int
    bits: int
    k_list: tuple[int, ...]
    crc32: int
    header_bytes: int
    payload_raw_bytes: int
    total_bytes: int


@dataclass(frozen=True, slots=True)
class CKZDecodeResult:
    header: CodecHeader
    raw_channels: tuple[np.ndarray, ...]
    clipped_channels: tuple[np.ndarray, ...]


@dataclass(frozen=True, slots=True)
class DCTResult:
    reconstructed_raw: np.ndarray
    reconstructed_clipped: np.ndarray
    nonzero_coeffs: int
    total_coeffs: int
    nz_ratio: float
    encoded_bytes: int
    bpp: float
    mode: str
    param_value: int
