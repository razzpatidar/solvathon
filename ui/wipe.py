"""Offline HTML/JS before-after drag curtain component (INPUT_BOUNDARY ID-AL2).

Security invariant (SEC-UI-001): embeds ONLY server-generated base64 PNG
data URLs and validated positive integers. Zero filenames, user text, or external URLs.

Traces: SEC-UI-001
"""
from __future__ import annotations

import base64
import io
import numpy as np
from PIL import Image


def _array_to_png_b64(img_u8: np.ndarray) -> str:
    arr = np.asarray(img_u8, dtype=np.uint8)
    if arr.ndim == 2:
        pil = Image.fromarray(arr, mode="L")
    elif arr.ndim == 3 and arr.shape[2] == 3:
        pil = Image.fromarray(arr, mode="RGB")
    else:
        raise ValueError(f"Expected 2D grayscale or 3D RGB uint8 array, got shape {arr.shape}")
    buf = io.BytesIO()
    pil.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_wipe_html(
    original_u8: np.ndarray,
    compressed_u8: np.ndarray,
    display_height_px: int = 440,
) -> str:
    """Build self-contained HTML string comparing original vs compressed with a drag handle."""
    if original_u8.shape != compressed_u8.shape:
        raise ValueError("Original and compressed images must share identical shapes")
    orig_b64 = _array_to_png_b64(original_u8)
    comp_b64 = _array_to_png_b64(compressed_u8)
    h, w = original_u8.shape[:2]
    safe_h = int(np.clip(display_height_px, 240, 680))
    aspect = float(w) / max(1.0, float(h))
    safe_w = int(np.clip(round(safe_h * aspect), 220, 960))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: transparent;
    font-family: 'Segoe UI', system-ui, sans-serif;
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 4px 0 8px 0;
  }}
  .wrap {{
    position: relative;
    width: {safe_w}px;
    max-width: 100%;
    height: {safe_h}px;
    overflow: hidden;
    border-radius: 10px;
    border: 1px solid #CBD5E1;
    background: #FFFFFF;
    user-select: none;
    touch-action: none;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.08);
  }}
  .wrap img {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: contain;
    pointer-events: none;
    background: #FFFFFF;
  }}
  .top-layer {{
    position: absolute;
    inset: 0;
    clip-path: inset(0 50% 0 0);
  }}
  .divider {{
    position: absolute;
    top: 0;
    bottom: 0;
    left: 50%;
    width: 2px;
    background: #3730A3;
    transform: translateX(-1px);
    pointer-events: none;
  }}
  .knob {{
    position: absolute;
    top: 50%;
    left: 50%;
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: #3730A3;
    color: #FFFFFF;
    border: 2px solid #FFFFFF;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 700;
    transform: translate(-50%, -50%);
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.25);
    pointer-events: none;
  }}
  .tag {{
    position: absolute;
    top: 10px;
    padding: 3px 9px;
    border-radius: 999px;
    font-family: 'Cascadia Mono', Consolas, monospace;
    font-size: 11px;
    font-weight: 700;
    background: rgba(15, 23, 42, 0.78);
    color: #FFFFFF;
    pointer-events: none;
  }}
  .tag-left {{ left: 10px; }}
  .tag-right {{ right: 10px; }}
  .scrubber {{
    margin-top: 8px;
    width: {safe_w}px;
    max-width: 100%;
    accent-color: #3730A3;
  }}
</style>
</head>
<body>
  <div class="wrap" id="stage" aria-label="Before and after image comparison">
    <img src="data:image/png;base64,{comp_b64}" alt="Compressed" />
    <div class="top-layer" id="topLayer">
      <img src="data:image/png;base64,{orig_b64}" alt="Original" />
    </div>
    <span class="tag tag-left">ORIGINAL</span>
    <span class="tag tag-right">COMPRESSED</span>
    <div class="divider" id="divider"></div>
    <div class="knob" id="knob">&#8596;</div>
  </div>
  <input class="scrubber" id="range" type="range" min="0" max="100" value="50" aria-label="Split position" />
<script>
  (function () {{
    const stage = document.getElementById("stage");
    const topLayer = document.getElementById("topLayer");
    const divider = document.getElementById("divider");
    const knob = document.getElementById("knob");
    const range = document.getElementById("range");
    let dragging = false;

    function applyPct(pct) {{
      const clamped = Math.max(0, Math.min(100, pct));
      topLayer.style.clipPath = "inset(0 " + (100 - clamped) + "% 0 0)";
      divider.style.left = clamped + "%";
      knob.style.left = clamped + "%";
      range.value = String(Math.round(clamped));
    }}

    function fromClientX(x) {{
      const rect = stage.getBoundingClientRect();
      if (rect.width <= 0) return;
      applyPct(((x - rect.left) / rect.width) * 100);
    }}

    stage.addEventListener("pointerdown", function (e) {{
      dragging = true;
      stage.setPointerCapture(e.pointerId);
      fromClientX(e.clientX);
    }});
    stage.addEventListener("pointermove", function (e) {{
      if (dragging) fromClientX(e.clientX);
    }});
    stage.addEventListener("pointerup", function () {{ dragging = false; }});
    stage.addEventListener("pointercancel", function () {{ dragging = false; }});
    range.addEventListener("input", function () {{
      applyPct(Number(range.value));
    }});
  }})();
</script>
</body>
</html>"""
