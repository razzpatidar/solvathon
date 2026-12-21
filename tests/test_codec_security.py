"""Security & binary codec adversarial tests (CKZ1 CRC32, bomb defense, upload, wipe HTML).

Traces: REQ-CODEC-001, SEC-INPUT-001, SEC-CODEC-001, SEC-UI-001
"""
from __future__ import annotations

import io
import struct
import unittest
import zlib
import numpy as np
from PIL import Image

from math_core import (
    CKZ_MAGIC,
    CodecValidationError,
    UploadValidationError,
    generate_sample,
    inspect_ckz_header,
    load_image_bytes,
    pack_ckz,
    psnr,
    svd_fast,
    unpack_ckz,
)
from ui.wipe import build_wipe_html


def _png_bytes(img: Image.Image) -> bytes:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TestCodecAndSecurity(unittest.TestCase):
    def test_ckz1_roundtrip_8_and_16_bit_req_codec_001(self) -> None:
        # traces: REQ-CODEC-001
        sample = generate_sample("Synthetic Landscape", size=96)
        svds = [svd_fast(sample.rgb[:, :, c]) for c in range(3)]
        b8 = pack_ckz(svds, [16, 16, 16], bits=8, color_mode="RGB")
        b16 = pack_ckz(svds, [16, 16, 16], bits=16, color_mode="RGB")
        d8, d16 = unpack_ckz(b8), unpack_ckz(b16)
        self.assertEqual(d8.header.magic, "CKZ1")
        self.assertEqual(d8.header.k_list, (16, 16, 16))
        self.assertEqual(d16.header.bits, 16)
        p8 = psnr(sample.rgb, np.stack(d8.clipped_channels, axis=2))
        p16 = psnr(sample.rgb, np.stack(d16.clipped_channels, axis=2))
        self.assertGreater(p8, 25.0)
        self.assertGreaterEqual(p16, p8)

    def test_ckz1_rejects_corruption_trailing_bytes_and_bombs_sec_codec_001(self) -> None:
        # traces: SEC-CODEC-001
        sample = generate_sample("Geometric Emblem", size=64)
        valid = pack_ckz([svd_fast(sample.gray)], [6], bits=8, color_mode="GRAY")
        hdr = inspect_ckz_header(valid)
        self.assertEqual(hdr.color_mode, "GRAY")

        with self.assertRaises(CodecValidationError):
            unpack_ckz(b"")
        with self.assertRaises(CodecValidationError):
            unpack_ckz(b"BAD!" + valid[4:])
        with self.assertRaises(CodecValidationError):
            unpack_ckz(valid[:4] + b"\x99" + valid[5:])
        with self.assertRaises(CodecValidationError):
            unpack_ckz(valid + b"\x00")
        with self.assertRaises(CodecValidationError):
            unpack_ckz(valid[:-4])

        # Flip 1 bit in CRC32 field.
        crc_flipped = bytearray(valid)
        crc_flipped[hdr.header_bytes - 1] ^= 0x01
        with self.assertRaises(CodecValidationError):
            unpack_ckz(bytes(crc_flipped))

        # Recompress valid payload with 1 flipped byte but keep original CRC32 -> caught!
        raw_payload = bytearray(zlib.decompress(valid[hdr.header_bytes:]))
        raw_payload[0] ^= 0xFF
        tampered = valid[:hdr.header_bytes] + zlib.compress(bytes(raw_payload))
        with self.assertRaises(CodecValidationError):
            unpack_ckz(tampered)

        # Crafted zip-bomb: claims tiny 4x4 payload, zlib stream expands to 64 KB.
        bomb_hdr = struct.pack("<4sBBHHBBHI", CKZ_MAGIC, 1, 0, 4, 4, 1, 8, 1, 0)
        bomb = bomb_hdr + zlib.compress(b"\x00" * 65536, level=9)
        with self.assertRaises(CodecValidationError):
            unpack_ckz(bomb)

        # Negative singular value & NaN scale rejected even with valid CRC32.
        bad_payload = bytearray(zlib.decompress(valid[hdr.header_bytes:]))
        bad_payload[0:4] = struct.pack("<f", -1.0)
        bad_crc = struct.pack("<I", zlib.crc32(bad_payload) & 0xFFFFFFFF)
        bad_blob = valid[:hdr.header_bytes - 4] + bad_crc + zlib.compress(bytes(bad_payload))
        with self.assertRaises(CodecValidationError):
            unpack_ckz(bad_blob)

        nan_payload = bytearray(zlib.decompress(valid[hdr.header_bytes:]))
        nan_payload[0:4] = struct.pack("<f", float("nan"))
        nan_crc = struct.pack("<I", zlib.crc32(nan_payload) & 0xFFFFFFFF)
        nan_blob = valid[:hdr.header_bytes - 4] + nan_crc + zlib.compress(bytes(nan_payload))
        with self.assertRaises(CodecValidationError):
            unpack_ckz(nan_blob)

    def test_upload_boundary_rejects_bad_inputs_sec_input_001(self) -> None:
        # traces: SEC-INPUT-001
        with self.assertRaises(UploadValidationError):
            load_image_bytes(b"")
        with self.assertRaises(UploadValidationError):
            load_image_bytes(b"not an image", label="evil.png")
        with self.assertRaises(UploadValidationError):
            load_image_bytes(b"x" * 100, max_upload_bytes=50)

        gif_buf = io.BytesIO()
        Image.new("RGB", (8, 8), (10, 20, 30)).save(gif_buf, format="GIF")
        with self.assertRaises(UploadValidationError):
            load_image_bytes(gif_buf.getvalue(), label="anim.gif")

        big_png = _png_bytes(Image.new("RGB", (100, 100), (0, 0, 0)))
        with self.assertWarns(Image.DecompressionBombWarning):
            with self.assertRaises(UploadValidationError):
                load_image_bytes(big_png, max_pixels=5000)

        rgba = Image.new("RGBA", (32, 32), (255, 0, 0, 0))
        bundle = load_image_bytes(_png_bytes(rgba), label="transparent.png", max_dim=64)
        self.assertEqual(bundle.rgb.shape, (32, 32, 3))
        self.assertTrue(np.all(bundle.rgb == 255))

    def test_wipe_html_offline_and_no_external_urls_sec_ui_001(self) -> None:
        # traces: SEC-UI-001
        sample = generate_sample("Geometric Emblem", size=64)
        markup = build_wipe_html(sample.rgb, sample.rgb, display_height_px=400)
        self.assertIn("data:image/png;base64,", markup)
        self.assertNotIn("http://", markup)
        self.assertNotIn("https://", markup)
        self.assertNotIn("//cdn", markup)
        self.assertNotIn("<script src=", markup)


if __name__ == "__main__":
    unittest.main()
