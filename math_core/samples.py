"""Offline procedural math samples and hardened untrusted image upload loader.

Traces: SEC-INPUT-001, DERIVED-MATH-001
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import io
import numpy as np
from PIL import Image, ImageDraw, ImageOps, UnidentifiedImageError

from .types import ImageBundle

MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_FORMATS = frozenset({"PNG", "JPEG", "BMP", "WEBP"})

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS

SAMPLE_NAMES: tuple[str, ...] = (
    "Synthetic Landscape",
    "Geometric Emblem",
    "Typography & Grid",
    "Checkerboard & Stripes",
    "Zone Plate Chart",
    "White Noise Control",
)


class UploadValidationError(ValueError):
    """User-safe upload validation error (no internal paths or tracebacks)."""


def _rgb_to_gray_u8(rgb: np.ndarray) -> np.ndarray:
    lum = (
        0.299 * rgb[:, :, 0].astype(np.float64)
        + 0.587 * rgb[:, :, 1].astype(np.float64)
        + 0.114 * rgb[:, :, 2].astype(np.float64)
    )
    return np.clip(np.rint(lum), 0.0, 255.0).astype(np.uint8)


def _bundle_from_rgb(
    name: str,
    source_label: str,
    rgb: np.ndarray,
    key_bytes: bytes,
    orig_wh: tuple[int, int],
) -> ImageBundle:
    rgb_ro = np.ascontiguousarray(rgb, dtype=np.uint8)
    gray_ro = _rgb_to_gray_u8(rgb_ro)
    rgb_ro.setflags(write=False)
    gray_ro.setflags(write=False)
    return ImageBundle(
        name=name,
        source_label=source_label,
        rgb=rgb_ro,
        gray=gray_ro,
        sha256=hashlib.sha256(key_bytes).hexdigest(),
        original_size=orig_wh,
    )


@lru_cache(maxsize=24)
def generate_sample(name: str, size: int = 320) -> ImageBundle:
    s = int(np.clip(size, 64, 512))
    yy, xx = np.mgrid[0:s, 0:s].astype(np.float64)
    yn = yy / max(1, s - 1)
    xn = xx / max(1, s - 1)

    match name:
        case "Synthetic Landscape":
            img = np.zeros((s, s, 3), dtype=np.float64)
            horizon = 0.58
            sky_t = np.clip(yn / horizon, 0.0, 1.0)
            img[:, :, 0] = 35.0 + 205.0 * (sky_t ** 1.45)
            img[:, :, 1] = 56.0 + 138.0 * (sky_t ** 1.1)
            img[:, :, 2] = 138.0 + 30.0 * (1.0 - sky_t)

            dist_sun = np.sqrt((xn - 0.72) ** 2 + (yn - 0.34) ** 2)
            glow = np.exp(-((dist_sun / 0.16) ** 2))
            disc = np.clip((0.068 - dist_sun) * s * 0.45, 0.0, 1.0)
            img[:, :, 0] += 90.0 * glow + 40.0 * disc
            img[:, :, 1] += 70.0 * glow + 65.0 * disc
            img[:, :, 2] += 18.0 * glow + 45.0 * disc

            r1 = 0.44 + 0.09 * np.sin(2.0 * np.pi * xn * 1.4 + 0.5) + 0.045 * np.sin(2.0 * np.pi * xn * 3.7)
            img[(yn >= r1) & (yn < horizon)] = np.array([72.0, 74.0, 118.0])

            r2 = 0.50 + 0.075 * np.cos(2.0 * np.pi * xn * 2.1 - 0.3) + 0.025 * np.sin(2.0 * np.pi * xn * 6.5)
            m2 = (yn >= r2) & (yn < horizon)
            shade = 0.8 + 0.25 * xn[m2]
            img[m2, 0], img[m2, 1], img[m2, 2] = 34.0 * shade, 68.0 * shade, 92.0 * shade

            water = yn >= horizon
            ref_y = np.clip(2.0 * horizon - yn, 0.0, 1.0)
            rip = 0.012 * np.sin(2.0 * np.pi * yn * 48.0 + 3.0 * np.sin(2.0 * np.pi * xn * 5.0))
            ry_i = np.clip((ref_y * (s - 1)).astype(int), 0, s - 1)
            rx_i = np.clip((np.clip(xn + rip, 0.0, 1.0) * (s - 1)).astype(int), 0, s - 1)
            img[water] = img[ry_i, rx_i][water] * np.array([0.74, 0.82, 0.94]) + np.array([10.0, 18.0, 34.0])

            rng = np.random.default_rng(7)
            bank = yn >= (0.85 + 0.03 * np.sin(2.0 * np.pi * xn * 3.0))
            tex = rng.normal(0.0, 10.0, size=(s, s))
            img[bank, 0] = 28.0 + tex[bank] * 0.5
            img[bank, 1] = 86.0 + tex[bank]
            img[bank, 2] = 52.0 + tex[bank] * 0.4
            rgb = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

        case "Geometric Emblem":
            img = np.zeros((s, s, 3), dtype=np.float64)
            img[:, :, 0] = 240.0 - 42.0 * yn
            img[:, :, 1] = 244.0 - 30.0 * xn
            img[:, :, 2] = 250.0 - 20.0 * yn
            dx, dy = xn - 0.5, yn - 0.5
            rad = np.sqrt(dx * dx + dy * dy)
            l1 = np.abs(dx) + np.abs(dy)
            grid = (np.abs(np.sin(np.pi * xn * 8.0)) < 0.03) | (np.abs(np.sin(np.pi * yn * 8.0)) < 0.03)
            img[grid] = np.array([216.0, 224.0, 238.0])
            img[(rad >= 0.34) & (rad <= 0.39)] = np.array([55.0, 48.0, 163.0])
            img[(rad >= 0.21) & (rad <= 0.245)] = np.array([15.0, 118.0, 110.0])
            dm = l1 <= 0.165
            t = (0.165 - l1[dm]) / 0.165
            img[dm, 0], img[dm, 1], img[dm, 2] = 49.0 + 70.0 * t, 46.0 + 90.0 * t, 129.0 + 95.0 * t
            img[(yn >= 0.07) & (yn <= 0.095) & (xn >= 0.12) & (xn <= 0.88)] = np.array([55.0, 48.0, 163.0])
            img[(yn >= 0.905) & (yn <= 0.93) & (xn >= 0.12) & (xn <= 0.88)] = np.array([15.0, 118.0, 110.0])
            img[rad <= 0.038] = np.array([248.0, 250.0, 252.0])
            rgb = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

        case "Typography & Grid":
            # Crisp high-contrast strokes expose Gibbs ringing in block DCT vs smooth SVD decay.
            canvas = Image.new("RGB", (s, s), (248, 250, 252))
            draw = ImageDraw.Draw(canvas)
            step = max(16, s // 10)
            for pos in range(step, s, step):
                draw.line([(pos, 0), (pos, s)], fill=(226, 232, 240), width=1)
                draw.line([(0, pos), (s, pos)], fill=(226, 232, 240), width=1)
            pad = max(10, s // 14)
            draw.rectangle([pad, pad, s - pad, int(s * 0.24)], fill=(55, 48, 163))
            draw.rectangle([pad, int(s * 0.30), s - pad, int(s * 0.68)], fill=(255, 255, 255), outline=(15, 23, 42), width=max(1, s // 128))
            draw.rectangle([pad, int(s * 0.74), s - pad, s - pad], fill=(15, 118, 110))
            font_sz = max(10, s // 13)
            draw.text((pad + 10, int(s * 0.12)), "A = U S V^T", fill=(255, 255, 255), font_size=font_sz)
            draw.text((pad + 10, int(s * 0.36)), "CHITRAKALA", fill=(15, 23, 42), font_size=int(font_sz * 1.1))
            draw.text((pad + 10, int(s * 0.50)), "RANK-k SVD", fill=(55, 48, 163), font_size=font_sz)
            draw.text((pad + 10, int(s * 0.80)), "IIST 2026", fill=(255, 255, 255), font_size=font_sz)
            rgb = np.asarray(canvas, dtype=np.uint8)

        case "Checkerboard & Stripes":
            bx = (np.floor(xn * 8.0) % 2 == 0).astype(np.float64)
            by = (np.floor(yn * 8.0) % 2 == 0).astype(np.float64)
            checker = np.abs(bx - by)
            img = np.zeros((s, s, 3), dtype=np.float64)
            img[:, :, 0] = 28.0 + 210.0 * checker
            img[:, :, 1] = 36.0 + 195.0 * checker
            img[:, :, 2] = 92.0 + 148.0 * checker
            rgb = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

        case "Zone Plate Chart":
            dx, dy = (xn - 0.5) * 2.0, (yn - 0.5) * 2.0
            r2 = dx * dx + dy * dy
            wave = 0.5 + 0.5 * np.cos(0.08 * s * r2)
            env = np.clip(1.15 - 0.55 * np.sqrt(r2), 0.2, 1.0)
            img = np.zeros((s, s, 3), dtype=np.float64)
            img[:, :, 0] = 20.0 + 225.0 * wave * env
            img[:, :, 1] = 25.0 + 220.0 * wave * env
            img[:, :, 2] = 45.0 + 205.0 * (0.3 + 0.7 * wave) * env
            rgb = np.clip(np.rint(img), 0.0, 255.0).astype(np.uint8)

        case "White Noise Control":
            rgb = np.random.default_rng(2026).integers(0, 256, size=(s, s, 3), dtype=np.uint8)

        case _:
            raise ValueError(f"Unknown sample name: {name!r}")

    return _bundle_from_rgb(name, "Built-in Sample", rgb, f"chitrakala:{name}:{s}".encode("utf-8"), (s, s))


def load_image_bytes(
    data: bytes,
    label: str = "Uploaded Image",
    max_dim: int = 320,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    max_pixels: int = MAX_IMAGE_PIXELS,
) -> ImageBundle:
    if not isinstance(data, (bytes, bytearray)) or not data:
        raise UploadValidationError("Uploaded file is empty.")
    if len(data) > max_upload_bytes:
        raise UploadValidationError(f"File exceeds the {max_upload_bytes / (1024 * 1024):.0f} MB upload limit.")

    cap = int(np.clip(max_dim, 64, 512))
    raw_bytes = bytes(data)
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = max_pixels
    try:
        with Image.open(io.BytesIO(raw_bytes)) as opened:
            fmt = (opened.format or "").upper()
            if fmt not in ALLOWED_FORMATS:
                raise UploadValidationError(
                    f"Unsupported image format. Allowed: {', '.join(sorted(ALLOWED_FORMATS))}."
                )
            w, h = opened.size
            if w < 1 or h < 1:
                raise UploadValidationError("Image has invalid dimensions.")
            if w * h > max_pixels:
                raise UploadValidationError(f"Image exceeds the {max_pixels // 1_000_000} MP pixel limit.")
            orig_wh = (w, h)
            opened.load()
            img = ImageOps.exif_transpose(opened)
    except UploadValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadValidationError("Image rejected: pixel count exceeds safety limit.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise UploadValidationError("Could not decode image. Upload a valid PNG, JPEG, BMP, or WEBP.") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit

    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        img = Image.alpha_composite(bg, rgba).convert("RGB")
    elif img.mode != "RGB":
        img = img.convert("RGB")

    if max(img.size) > cap:
        scale = cap / float(max(img.size))
        img = img.resize(
            (max(1, int(round(img.size[0] * scale))), max(1, int(round(img.size[1] * scale)))),
            Image.Resampling.LANCZOS,
        )

    return _bundle_from_rgb(str(label)[:64], "User Upload", np.asarray(img, dtype=np.uint8), raw_bytes, orig_wh)
