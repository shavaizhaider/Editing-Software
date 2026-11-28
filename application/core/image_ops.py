"""Core Qt-independent image I/O, pixel-preserving cropping, adjustments,
linear-algebra geometric transforms, and lossless/quality-controlled export.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

SUPPORTED_INPUT_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")

FILTER_NAMES = [
    "None",
    "Sepia",
    "Warm",
    "Cool",
    "Invert",
    "Soft Blur",
    "Sharpen",
    "Detail Boost",
]


def load_image(path: str) -> Image.Image:
    """Load an image safely, honoring EXIF orientation and preserving alpha
    if present (returns RGB or RGBA PIL.Image)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Image file not found: {path}")
    with Image.open(path) as img:
        img.load()
        transposed = ImageOps.exif_transpose(img)
        if transposed.mode in ("RGBA", "LA") or (
            transposed.mode == "P" and "transparency" in transposed.info
        ):
            return transposed.convert("RGBA")
        return transposed.convert("RGB")


def pixel_preserving_crop(image: Image.Image, x1: int, y1: int, x2: int, y2: int) -> Image.Image:
    """Extract the exact rectangular pixel region [x1:x2, y1:y2] from `image`.

    Mathematical guarantee:
    - Uses integer pixel coordinates clamped strictly to [0, width] x [0, height].
    - Performs ZERO resizing, interpolation, smoothing, or filtering.
    - Every pixel (u, v) in the output equals original pixel (x1 + u, y1 + v).
    - Preserves original channel mode (RGB/RGBA) and uint8 pixel values bit-for-bit.
    """
    w, h = image.size
    left = max(0, min(int(round(min(x1, x2))), w))
    right = max(0, min(int(round(max(x1, x2))), w))
    top = max(0, min(int(round(min(y1, y2))), h))
    bottom = max(0, min(int(round(max(y1, y2))), h))

    if right <= left or bottom <= top:
        raise ValueError(
            f"Invalid crop rectangle ({left}, {top}, {right}, {bottom}) for image size {w}x{h}."
        )

    arr = np.asarray(image)
    cropped_arr = np.ascontiguousarray(arr[top:bottom, left:right])
    return Image.fromarray(cropped_arr, mode=image.mode)


def apply_adjustments(
    image: Image.Image,
    brightness: float = 1.0,
    contrast: float = 1.0,
    saturation: float = 1.0,
    sharpness: float = 1.0,
    grayscale: bool = False,
    filter_name: str = "None",
) -> Image.Image:
    """Non-destructively apply adjustments and basic filters to `image`.

    Preserves alpha channel untouched if `image` is RGBA.
    """
    has_alpha = image.mode == "RGBA"
    alpha = image.getchannel("A") if has_alpha else None
    rgb = image.convert("RGB")

    if brightness != 1.0:
        rgb = ImageEnhance.Brightness(rgb).enhance(brightness)
    if contrast != 1.0:
        rgb = ImageEnhance.Contrast(rgb).enhance(contrast)
    if saturation != 1.0:
        rgb = ImageEnhance.Color(rgb).enhance(saturation)
    if sharpness != 1.0:
        rgb = ImageEnhance.Sharpness(rgb).enhance(sharpness)

    if grayscale:
        rgb = ImageOps.grayscale(rgb).convert("RGB")

    if filter_name and filter_name != "None":
        rgb = _apply_named_filter(rgb, filter_name)

    if has_alpha and alpha is not None:
        rgba = rgb.convert("RGBA")
        rgba.putalpha(alpha)
        return rgba
    return rgb


def _apply_named_filter(rgb: Image.Image, name: str) -> Image.Image:
    if name == "Sepia":
        arr = np.asarray(rgb, dtype=np.float32)
        matrix = np.array(
            [
                [0.393, 0.769, 0.189],
                [0.349, 0.686, 0.168],
                [0.272, 0.534, 0.131],
            ],
            dtype=np.float32,
        )
        sepia = np.clip(arr @ matrix.T, 0, 255).astype(np.uint8)
        return Image.fromarray(sepia, mode="RGB")
    if name == "Warm":
        arr = np.asarray(rgb, dtype=np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * 1.08 + 8, 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * 1.02, 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * 0.90, 0, 255)
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if name == "Cool":
        arr = np.asarray(rgb, dtype=np.float32)
        arr[..., 0] = np.clip(arr[..., 0] * 0.90, 0, 255)
        arr[..., 1] = np.clip(arr[..., 1] * 1.02, 0, 255)
        arr[..., 2] = np.clip(arr[..., 2] * 1.10 + 8, 0, 255)
        return Image.fromarray(arr.astype(np.uint8), mode="RGB")
    if name == "Invert":
        return ImageOps.invert(rgb)
    if name == "Soft Blur":
        return rgb.filter(ImageFilter.GaussianBlur(radius=1.8))
    if name == "Sharpen":
        return rgb.filter(ImageFilter.SHARPEN)
    if name == "Detail Boost":
        return rgb.filter(ImageFilter.UnsharpMask(radius=2.0, percent=150, threshold=3))
    return rgb


def build_affine_matrix(
    width: int,
    height: int,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
) -> np.ndarray:
    """Build the 3x3 forward homogeneous transformation matrix around image center.

    Maps input pixel coordinates [x, y, 1]^T -> output [x', y', 1]^T:
        M = T(cx + tx, cy + ty) @ R(theta) @ S(sx, sy) @ T(-cx, -cy)
    """
    cx = width / 2.0
    cy = height / 2.0

    t_to_origin = np.array([[1.0, 0.0, -cx], [0.0, 1.0, -cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    sx = -scale if flip_h else scale
    sy = -scale if flip_v else scale
    s_mat = np.array([[sx, 0.0, 0.0], [0.0, sy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    theta = np.deg2rad(angle_deg)
    c, s = np.cos(theta), np.sin(theta)
    r_mat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    t_back = np.array(
        [[1.0, 0.0, cx + tx], [0.0, 1.0, cy + ty], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return t_back @ r_mat @ s_mat @ t_to_origin


def apply_matrix_transform(
    image: Image.Image,
    angle_deg: float = 0.0,
    scale: float = 1.0,
    tx: float = 0.0,
    ty: float = 0.0,
    flip_h: bool = False,
    flip_v: bool = False,
    expand_canvas: bool = False,
) -> Tuple[Image.Image, np.ndarray]:
    """Apply linear-algebra transformation to `image` and return (result, forward_3x3_matrix).

    Uses exact pixel permutation for 90-degree multiples when scale==1 and tx==ty==0,
    and inverse 3x3 affine mapping (PIL Image.transform) otherwise.
    """
    w, h = image.size
    mat = build_affine_matrix(w, h, angle_deg, scale, tx, ty, flip_h, flip_v)

    # Exact lossless path for pure 90-deg rotations / flips / identity
    norm_angle = angle_deg % 360.0
    if abs(scale - 1.0) < 1e-6 and abs(tx) < 1e-6 and abs(ty) < 1e-6:
        if norm_angle in (0.0, 90.0, 180.0, 270.0):
            out = image.copy()
            if flip_h:
                out = ImageOps.mirror(out)
            if flip_v:
                out = ImageOps.flip(out)
            if norm_angle == 90.0:
                out = out.transpose(Image.Transpose.ROTATE_270)  # clockwise in screen coords (+theta)
            elif norm_angle == 180.0:
                out = out.transpose(Image.Transpose.ROTATE_180)
            elif norm_angle == 270.0:
                out = out.transpose(Image.Transpose.ROTATE_90)
            return out, mat

    out_w, out_h = w, h
    mat_for_transform = mat
    if expand_canvas:
        corners = np.array([[0, 0, 1], [w, 0, 1], [w, h, 1], [0, h, 1]], dtype=np.float64).T
        transformed = mat @ corners
        min_x, min_y = transformed[0].min(), transformed[1].min()
        max_x, max_y = transformed[0].max(), transformed[1].max()
        out_w = max(1, int(np.ceil(max_x - min_x)))
        out_h = max(1, int(np.ceil(max_y - min_y)))
        shift = np.array([[1.0, 0.0, -min_x], [0.0, 1.0, -min_y], [0.0, 0.0, 1.0]])
        mat_for_transform = shift @ mat

    inv = np.linalg.inv(mat_for_transform)
    coeffs = (inv[0, 0], inv[0, 1], inv[0, 2], inv[1, 0], inv[1, 1], inv[1, 2])
    fill = (0, 0, 0, 0) if image.mode == "RGBA" else (24, 25, 30)
    resample = Image.Resampling.BICUBIC
    out = image.transform((out_w, out_h), Image.Transform.AFFINE, coeffs, resample=resample, fillcolor=fill)
    return out, mat


def export_image(
    image: Image.Image,
    path: str,
    fmt: Optional[str] = None,
    jpeg_quality: int = 95,
    jpeg_bg: Tuple[int, int, int] = (255, 255, 255),
) -> Tuple[int, int, str]:
    """Export `image` at exact resolution without resizing.

    Returns (width, height, format_used).
    PNG preserves RGBA transparency losslessly; JPEG composites RGBA onto `jpeg_bg`.
    """
    ext = os.path.splitext(path)[1].lower()
    if fmt is None:
        if ext in (".jpg", ".jpeg"):
            fmt = "JPEG"
        elif ext == ".webp":
            fmt = "WEBP"
        elif ext == ".bmp":
            fmt = "BMP"
        else:
            fmt = "PNG"
    fmt = fmt.upper()
    if fmt == "JPG":
        fmt = "JPEG"

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    if fmt == "PNG":
        out = image if image.mode in ("RGB", "RGBA", "L") else image.convert("RGBA")
        out.save(path, format="PNG", compress_level=6)
    elif fmt == "JPEG":
        if image.mode == "RGBA":
            bg = Image.new("RGB", image.size, jpeg_bg)
            bg.paste(image, mask=image.getchannel("A"))
            out = bg
        else:
            out = image.convert("RGB")
        q = max(1, min(100, int(jpeg_quality)))
        out.save(path, format="JPEG", quality=q, subsampling=0 if q >= 90 else 2)
    else:
        out = image.convert("RGB") if fmt == "BMP" and image.mode == "RGBA" else image
        out.save(path, format=fmt)

    return out.width, out.height, fmt
