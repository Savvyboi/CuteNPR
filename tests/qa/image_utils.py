"""Pure-Python + NumPy PNG I/O, SSIM/PSNR/MAE metrics, Inferno heatmaps, and contact sheets."""

from __future__ import annotations

import math
from pathlib import Path
import struct
from typing import Sequence
import zlib

import numpy as np


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def read_png_rgba(path: Path) -> np.ndarray:
    """Decode an 8-bit or 16-bit non-interlaced Grayscale/RGB/RGBA PNG to (H, W, 4) uint8."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos < len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, flt, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            if bit_depth not in (8, 16) or comp != 0 or flt != 0 or interlace != 0:
                raise ValueError(
                    f"Unsupported PNG format: bd={bit_depth} ct={color_type} il={interlace}"
                )
        elif ctype == b"IDAT":
            idat.extend(chunk)
        elif ctype == b"IEND":
            break

    channels = {0: 1, 2: 3, 6: 4}[color_type]
    bpp = channels * (2 if bit_depth == 16 else 1)
    raw = zlib.decompress(bytes(idat))
    stride = width * bpp
    out = np.zeros((height, width, channels), dtype=np.uint8)
    prev = np.zeros(stride, dtype=np.uint8)
    idx = 0

    for y in range(height):
        ftype = raw[idx]
        idx += 1
        scan = np.frombuffer(raw[idx : idx + stride], dtype=np.uint8).astype(np.int32)
        idx += stride
        if ftype == 0:
            recon = scan
        elif ftype == 1:
            recon = scan.copy()
            for i in range(bpp, stride):
                recon[i] = (recon[i] + recon[i - bpp]) & 0xFF
        elif ftype == 2:
            recon = (scan + prev.astype(np.int32)) & 0xFF
        elif ftype == 3:
            recon = scan.copy()
            for i in range(stride):
                left = recon[i - bpp] if i >= bpp else 0
                up = int(prev[i])
                recon[i] = (recon[i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            recon = scan.copy()
            for i in range(stride):
                a = recon[i - bpp] if i >= bpp else 0
                b = int(prev[i])
                c = int(prev[i - bpp]) if i >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[i] = (recon[i] + pr) & 0xFF
        else:
            raise ValueError(f"Unknown PNG filter type {ftype}")

        prev = recon.astype(np.uint8)
        if bit_depth == 16:
            out[y] = (
                np.frombuffer(prev.tobytes(), dtype=">u2").reshape(width, channels) >> 8
            ).astype(np.uint8)
        else:
            out[y] = prev.reshape(width, channels)

    if channels == 4:
        return out
    if channels == 3:
        alpha = np.full((height, width, 1), 255, dtype=np.uint8)
        return np.concatenate([out, alpha], axis=2)
    rgb = np.repeat(out, 3, axis=2)
    alpha = np.full((height, width, 1), 255, dtype=np.uint8)
    return np.concatenate([rgb, alpha], axis=2)


def write_png_rgba(path: Path, rgba: np.ndarray) -> None:
    """Encode an (H, W, 4) uint8 array as an RGBA8 PNG file."""
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"Expected (H, W, 4) RGBA array, got {arr.shape}")
    height, width, _ = arr.shape
    rows = arr.reshape(height, width * 4)
    filter_col = np.zeros((height, 1), dtype=np.uint8)
    raw = np.hstack([filter_col, rows]).tobytes()
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(raw, level=6))
        + _png_chunk(b"IEND", b"")
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png)


def compute_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute Wang et al. 7x7 windowed SSIM over RGB channels in [0, 1]."""
    if img_a.shape != img_b.shape:
        raise ValueError(f"Shape mismatch: {img_a.shape} vs {img_b.shape}")
    a = img_a[..., :3].astype(np.float64) / 255.0
    b = img_b[..., :3].astype(np.float64) / 255.0

    k = 7
    pad = k // 2

    def box_blur(arr: np.ndarray) -> np.ndarray:
        padded = np.pad(arr, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
        cs = np.cumsum(padded, axis=0)
        cs = np.pad(cs, ((1, 0), (0, 0), (0, 0)), mode="constant")
        vert = cs[k:] - cs[:-k]
        cs2 = np.cumsum(vert, axis=1)
        cs2 = np.pad(cs2, ((0, 0), (1, 0), (0, 0)), mode="constant")
        return (cs2[:, k:] - cs2[:, :-k]) / (k * k)

    mu_a = box_blur(a)
    mu_b = box_blur(b)
    mu_a2 = mu_a * mu_a
    mu_b2 = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sig_a2 = np.maximum(box_blur(a * a) - mu_a2, 0.0)
    sig_b2 = np.maximum(box_blur(b * b) - mu_b2, 0.0)
    sig_ab = box_blur(a * b) - mu_ab

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    num = (2.0 * mu_ab + c1) * (2.0 * sig_ab + c2)
    den = (mu_a2 + mu_b2 + c1) * (sig_a2 + sig_b2 + c2)
    return float(np.mean(num / den))


def compare_images(curr: np.ndarray, ref: np.ndarray) -> dict[str, float | int | None]:
    """Compare two RGBA images and return SSIM, PSNR (dB), MAE, max diff, and changed %."""
    if curr.shape != ref.shape:
        ref = resize_nearest(ref, curr.shape[1], curr.shape[0])
    diff = np.abs(curr[..., :3].astype(np.float64) - ref[..., :3].astype(np.float64))
    mse = float(np.mean(diff * diff))
    mae = float(np.mean(diff))
    max_diff = int(np.max(diff))
    changed_pct = float(np.mean(np.max(diff, axis=2) > 2.0) * 100.0)
    ssim = compute_ssim(curr, ref)
    psnr_db = None if mse == 0.0 else float(20.0 * math.log10(255.0 / math.sqrt(mse)))
    return {
        "ssim": round(ssim, 5),
        "psnr_db": round(psnr_db, 2) if psnr_db is not None else None,
        "mae": round(mae, 3),
        "max_diff": max_diff,
        "changed_pct": round(changed_pct, 2),
    }


_INFERNO_STOPS = np.array(
    [
        [7, 7, 13],      # #07070d
        [92, 22, 110],   # #5c166e
        [196, 50, 65],   # #c43241
        [245, 132, 31],  # #f5841f
        [252, 244, 114], # #fcf472
    ],
    dtype=np.float32,
)


def _build_inferno_lut() -> np.ndarray:
    t = np.linspace(0.0, len(_INFERNO_STOPS) - 1, 256, dtype=np.float32)
    idx0 = np.clip(np.floor(t).astype(np.int32), 0, len(_INFERNO_STOPS) - 2)
    frac = (t - idx0)[:, None]
    rgb = _INFERNO_STOPS[idx0] * (1.0 - frac) + _INFERNO_STOPS[idx0 + 1] * frac
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


_INFERNO_LUT = _build_inferno_lut()


def make_diff_heatmap(curr: np.ndarray, ref: np.ndarray, gain: float = 10.0) -> np.ndarray:
    """Return an RGBA8 Inferno-mapped diff heatmap amplifying max-channel RGB difference."""
    if curr.shape != ref.shape:
        ref = resize_nearest(ref, curr.shape[1], curr.shape[0])
    d = np.max(
        np.abs(curr[..., :3].astype(np.float32) - ref[..., :3].astype(np.float32)),
        axis=2,
    )
    mag = np.clip((d / 255.0) * gain * 255.0, 0.0, 255.0).astype(np.uint8)
    rgb = _INFERNO_LUT[mag]
    alpha = np.full((curr.shape[0], curr.shape[1], 1), 255, dtype=np.uint8)
    return np.concatenate([rgb, alpha], axis=2)


def analyze_image_health(rgba: np.ndarray) -> dict[str, object]:
    """Compute contrast, exposure percentiles, saturation/crush rates, and alpha coverage."""
    rgb = rgba[..., :3].astype(np.float32)
    alpha = rgba[..., 3]
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    return {
        "width": int(rgba.shape[1]),
        "height": int(rgba.shape[0]),
        "mean_rgb": [round(float(rgb[..., c].mean()), 1) for c in range(3)],
        "std_rgb": round(float(rgb.std()), 2),
        "luma_mean": round(float(luma.mean()), 1),
        "luma_p05": round(float(np.percentile(luma, 5)), 1),
        "luma_p95": round(float(np.percentile(luma, 95)), 1),
        "alpha_min": int(alpha.min()),
        "alpha_max": int(alpha.max()),
        "opaque_pct": round(float(np.mean(alpha >= 250) * 100.0), 1),
        "saturated_pct": round(float(np.mean(np.max(rgb, axis=2) >= 254.0) * 100.0), 2),
        "crushed_pct": round(float(np.mean(np.max(rgb, axis=2) <= 2.0) * 100.0), 2),
    }


def resize_nearest(rgba: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    h, w = rgba.shape[:2]
    if w == target_w and h == target_h:
        return rgba
    ys = np.clip((np.arange(target_h) * h // target_h), 0, h - 1)
    xs = np.clip((np.arange(target_w) * w // target_w), 0, w - 1)
    return rgba[ys[:, None], xs[None, :]]


def resize_box(rgba: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Simple bilinear-like resize suitable for crisp contact-sheet thumbnails."""
    h, w = rgba.shape[:2]
    if w == target_w and h == target_h:
        return rgba
    ys = (np.arange(target_h, dtype=np.float32) + 0.5) * (h / target_h) - 0.5
    xs = (np.arange(target_w, dtype=np.float32) + 0.5) * (w / target_w) - 0.5
    ys = np.clip(ys, 0.0, h - 1.0)
    xs = np.clip(xs, 0.0, w - 1.0)
    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    f = rgba.astype(np.float32)
    top = f[y0[:, None], x0[None, :]] * (1.0 - wx) + f[y0[:, None], x1[None, :]] * wx
    bot = f[y1[:, None], x0[None, :]] * (1.0 - wx) + f[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(out + 0.5, 0.0, 255.0).astype(np.uint8)


# Compact 5x7 uppercase bitmap font (each glyph is 7 rows of 5-bit patterns).
_FONT_5X7: dict[str, tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "0": ("01110", "10011", "10101", "10101", "11001", "10001", "01110"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    "4": ("00010", "00110", "01010", "10010", "11111", "00010", "00010"),
    "5": ("11111", "10000", "11110", "00001", "00001", "10001", "01110"),
    "6": ("01110", "10000", "10000", "11110", "10001", "10001", "01110"),
    "7": ("11111", "00001", "00010", "00100", "01000", "01000", "01000"),
    "8": ("01110", "10001", "10001", "01110", "10001", "10001", "01110"),
    "9": ("01110", "10001", "10001", "01111", "00001", "00010", "01100"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
    ".": ("00000", "00000", "00000", "00000", "00000", "01100", "01100"),
    ",": ("00000", "00000", "00000", "00000", "00100", "00100", "01000"),
    ":": ("00000", "01100", "01100", "00000", "01100", "01100", "00000"),
    "-": ("00000", "00000", "00000", "11111", "00000", "00000", "00000"),
    "_": ("00000", "00000", "00000", "00000", "00000", "00000", "11111"),
    "+": ("00000", "00100", "00100", "11111", "00100", "00100", "00000"),
    "/": ("00001", "00010", "00010", "00100", "01000", "01000", "10000"),
    "&": ("01100", "10010", "10100", "01000", "10101", "10010", "01101"),
    "(": ("00010", "00100", "01000", "01000", "01000", "00100", "00010"),
    ")": ("01000", "00100", "00010", "00010", "00010", "00100", "01000"),
    "%": ("11001", "11010", "00010", "00100", "01000", "01011", "10011"),
    "=": ("00000", "00000", "11111", "00000", "11111", "00000", "00000"),
    "<": ("00010", "00100", "01000", "10000", "01000", "00100", "00010"),
    ">": ("01000", "00100", "00010", "00001", "00010", "00100", "01000"),
    "!": ("00100", "00100", "00100", "00100", "00100", "00000", "00100"),
    "[": ("01110", "01000", "01000", "01000", "01000", "01000", "01110"),
    "]": ("01110", "00010", "00010", "00010", "00010", "00010", "01110"),
    "|": ("00100", "00100", "00100", "00100", "00100", "00100", "00100"),
    "*": ("00000", "10101", "01110", "11111", "01110", "10101", "00000"),
    "~": ("00000", "00000", "01000", "10101", "00010", "00000", "00000"),
    "?": ("01110", "10001", "00010", "00100", "00100", "00000", "00100"),
    "'": ("00100", "00100", "01000", "00000", "00000", "00000", "00000"),
}


def draw_text(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int, int] = (232, 236, 244, 255),
    scale: int = 2,
) -> None:
    """Draw uppercase bitmap text onto an RGBA8 numpy array in-place."""
    h, w = canvas.shape[:2]
    cx = x
    for ch in text.upper():
        glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
        for ry, row in enumerate(glyph):
            for rx, bit in enumerate(row):
                if bit != "1":
                    continue
                py0 = y + ry * scale
                px0 = cx + rx * scale
                py1 = min(h, py0 + scale)
                px1 = min(w, px0 + scale)
                if py0 >= 0 and px0 >= 0 and py0 < h and px0 < w:
                    canvas[py0:py1, px0:px1] = color
        cx += 6 * scale


def write_contact_sheet(
    path: Path,
    tiles: Sequence[tuple[str, np.ndarray]],
    cols: int = 3,
    tile_w: int = 420,
    tile_h: int = 315,
) -> None:
    """Compose labeled image tiles into a dark Lookdev studio contact-sheet PNG."""
    if not tiles:
        return
    cols = max(1, min(cols, len(tiles)))
    rows = (len(tiles) + cols - 1) // cols
    pad = 12
    bar_h = 30
    cell_h = bar_h + tile_h
    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = pad + rows * (cell_h + pad)

    canvas = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
    canvas[..., 0] = 18
    canvas[..., 1] = 20
    canvas[..., 2] = 26
    canvas[..., 3] = 255

    for idx, (label, img) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (cell_h + pad)
        # Subtle 1px border & header bar
        canvas[y0 : y0 + cell_h, x0 : x0 + tile_w] = (46, 52, 66, 255)
        canvas[y0 + 1 : y0 + bar_h, x0 + 1 : x0 + tile_w - 1] = (28, 32, 42, 255)
        draw_text(canvas, label[:32], x0 + 10, y0 + 8, color=(234, 238, 246, 255), scale=2)

        thumb = resize_box(img, tile_w - 2, tile_h - 1)
        canvas[y0 + bar_h : y0 + bar_h + tile_h - 1, x0 + 1 : x0 + tile_w - 1] = thumb

    write_png_rgba(path, canvas)


def crop_and_zoom_nearest(
    rgba: np.ndarray,
    u0: float,
    v0: float,
    u1: float,
    v1: float,
    target_w: int,
    target_h: int,
) -> np.ndarray:
    """Crop a normalized [0, 1] ROI and uniformly scale (nearest-neighbor) with letterboxing."""
    h, w = rgba.shape[:2]
    x0 = max(0, min(w - 1, int(round(u0 * w))))
    y0 = max(0, min(h - 1, int(round(v0 * h))))
    x1 = max(x0 + 1, min(w, int(round(u1 * w))))
    y1 = max(y0 + 1, min(h, int(round(v1 * h))))
    crop = rgba[y0:y1, x0:x1]
    crop_h, crop_w = crop.shape[:2]
    scale = min(target_w / max(crop_w, 1), target_h / max(crop_h, 1))
    fit_w = max(1, min(target_w, int(round(crop_w * scale))))
    fit_h = max(1, min(target_h, int(round(crop_h * scale))))
    scaled = resize_nearest(crop, fit_w, fit_h)
    canvas = np.zeros((target_h, target_w, 4), dtype=np.uint8)
    canvas[..., 0] = 18
    canvas[..., 1] = 20
    canvas[..., 2] = 26
    canvas[..., 3] = 255
    ox = (target_w - fit_w) // 2
    oy = (target_h - fit_h) // 2
    canvas[oy : oy + fit_h, ox : ox + fit_w] = scaled
    return canvas


def write_labeled_grid(
    path: Path,
    tiles: Sequence[tuple[str, str, np.ndarray]],
    cols: int = 2,
    tile_w: int = 560,
    tile_h: int = 400,
    nearest: bool = True,
) -> None:
    """Compose (title, subtitle, rgba) tiles into a dark studio diagnostic grid PNG."""
    if not tiles:
        return
    cols = max(1, min(cols, len(tiles)))
    rows = (len(tiles) + cols - 1) // cols
    pad = 14
    bar_h = 44
    cell_h = bar_h + tile_h
    sheet_w = pad + cols * (tile_w + pad)
    sheet_h = pad + rows * (cell_h + pad)

    canvas = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
    canvas[..., 0] = 18
    canvas[..., 1] = 20
    canvas[..., 2] = 26
    canvas[..., 3] = 255

    max_title = max(1, (tile_w - 20) // 12)
    max_sub = max(1, (tile_w - 20) // 6)
    resizer = resize_nearest if nearest else resize_box

    for idx, (title, subtitle, img) in enumerate(tiles):
        r = idx // cols
        c = idx % cols
        x0 = pad + c * (tile_w + pad)
        y0 = pad + r * (cell_h + pad)
        canvas[y0 : y0 + cell_h, x0 : x0 + tile_w] = (46, 52, 66, 255)
        canvas[y0 + 1 : y0 + bar_h, x0 + 1 : x0 + tile_w - 1] = (28, 32, 42, 255)
        draw_text(canvas, title[:max_title], x0 + 10, y0 + 8, color=(234, 238, 246, 255), scale=2)
        if subtitle:
            draw_text(
                canvas,
                subtitle[:max_sub],
                x0 + 10,
                y0 + 28,
                color=(158, 174, 204, 255),
                scale=1,
            )

        scaled = resizer(img, tile_w - 2, tile_h - 1)
        canvas[y0 + bar_h : y0 + bar_h + tile_h - 1, x0 + 1 : x0 + tile_w - 1] = scaled

    write_png_rgba(path, canvas)


def _draw_corner_tag(canvas: np.ndarray, text: str, x: int, y: int) -> None:
    """Draw a compact dark translucent-style tag with crisp white text in a panel corner."""
    h, w = canvas.shape[:2]
    tw = len(text) * 6 + 10
    th = 15
    x1 = min(w, x + tw)
    y1 = min(h, y + th)
    if x < x1 and y < y1:
        canvas[y:y1, x:x1] = (14, 16, 22, 255)
        draw_text(canvas, text, x + 5, y + 4, color=(238, 242, 248, 255), scale=1)


def write_comparison_sheet(
    path: Path,
    rows: Sequence[tuple[str, np.ndarray, np.ndarray, str]],
    tile_w: int = 360,
    tile_h: int = 270,
    diff_gain: float = 10.0,
) -> None:
    """Compose a 3-column visual diff sheet: BASELINE | CURRENT | DIFF X<gain>."""
    if not rows:
        return
    pad = 12
    gap = 6
    header_h = 34
    row_w = tile_w * 3 + gap * 2
    row_h = header_h + tile_h
    sheet_w = pad * 2 + row_w
    sheet_h = pad + len(rows) * (row_h + pad)

    canvas = np.zeros((sheet_h, sheet_w, 4), dtype=np.uint8)
    canvas[..., 0] = 18
    canvas[..., 1] = 20
    canvas[..., 2] = 26
    canvas[..., 3] = 255

    diff_tag = f"DIFF X{int(diff_gain) if float(diff_gain).is_integer() else diff_gain:g}"

    for ridx, (label, ref_rgba, curr_rgba, metric_line) in enumerate(rows):
        x0 = pad
        y0 = pad + ridx * (row_h + pad)
        canvas[y0 : y0 + row_h, x0 : x0 + row_w] = (46, 52, 66, 255)
        canvas[y0 + 1 : y0 + header_h, x0 + 1 : x0 + row_w - 1] = (28, 32, 42, 255)

        draw_text(canvas, label[:36], x0 + 10, y0 + 6, color=(234, 238, 246, 255), scale=2)
        if metric_line:
            max_m = max(1, (row_w - 20) // 6)
            draw_text(
                canvas,
                metric_line[:max_m],
                x0 + 10,
                y0 + 23,
                color=(158, 174, 204, 255),
                scale=1,
            )

        ref_panel = resize_box(ref_rgba, tile_w, tile_h - 1)
        curr_panel = resize_box(curr_rgba, tile_w, tile_h - 1)
        diff_hm = make_diff_heatmap(curr_rgba, ref_rgba, gain=diff_gain)
        diff_panel = resize_box(diff_hm, tile_w, tile_h - 1)

        py = y0 + header_h
        for pidx, (panel, tag) in enumerate(
            ((ref_panel, "BASE"), (curr_panel, "CURR"), (diff_panel, diff_tag))
        ):
            px = x0 + pidx * (tile_w + gap)
            canvas[py : py + tile_h - 1, px : px + tile_w] = panel
            _draw_corner_tag(canvas, tag, px + 6, py + 6)

    write_png_rgba(path, canvas)
