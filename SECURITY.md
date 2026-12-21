# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `1.0.x` | Yes |

## Scope and Threat Model

ChitraKala is designed as a single-user, offline, loopback-only application (`address = "127.0.0.1"` in `.streamlit/config.toml`) with XSRF protection enabled. It is not hardened for unauthenticated public internet exposure.

Primary untrusted input boundaries:
- **Image uploads (`math_core/samples.py`):** 15 MB byte limit, format allowlist (`PNG`, `JPEG`, `BMP`, `WEBP`), 25 MP pixel limit, `Image.MAX_IMAGE_PIXELS` restored in `finally`, EXIF transpose, RGBA-to-white compositing, and user-safe error messages.
- **CKZ1 binary decoder (`math_core/codec.py`):** fixed header validation, dimension and rank bounds, no `pickle` or ZIP parsing, bounded streaming `zlib.decompressobj` inflation, exact payload length and trailing-data rejection, CRC32 checksum verification, and finiteness/sign checks.
- **Inline comparison frame (`ui/wipe.py`):** embeds only server-generated base64 PNG data URLs and clamped integers via `st.iframe`, with zero external network requests or user-supplied text.
- **Runtime static check (`tools/project_checks.py`):** rejects `pickle` imports, `allow_pickle=True`, and `shell=True` in runtime modules.

## Reporting a Vulnerability

Do not open a public issue with exploit payloads or private details.

1. Use **GitHub Security Advisories** (Repository -> Security -> Report a vulnerability) if enabled on the repository.
2. Otherwise contact the repository maintainer directly with reproduction steps, affected version, and expected vs actual behavior.

You can expect an initial acknowledgement within a few days.
