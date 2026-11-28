"""Mathematical analysis operations for Calculus & Analytical Geometry.

Demonstrates:
  A. Calculus - Partial Derivatives & Image Gradients (Sobel dI/dx, dI/dy, |grad I|)
  B. Calculus - Limits & Continuity (boundary intensity jumps & Total Variation)
  C. Calculus - Gradient-Based Optimization (L1, MSE, PSNR reconstruction metrics)
  D. Calculus - Integration (discrete double integral Sum I(x,y) and Mean Intensity)
  E. Analytical Geometry - Pixel coordinates, crop dimensions, Euclidean distance
  F. Linear Algebra - Image intensity matrix slice & coordinate transform inspection
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class GradientResult:
    dx: np.ndarray          # float32 (H, W) signed partial derivative dI/dx
    dy: np.ndarray          # float32 (H, W) signed partial derivative dI/dy
    magnitude: np.ndarray   # float32 (H, W) |grad I| = sqrt(dx^2 + dy^2)
    dx_image: Image.Image
    dy_image: Image.Image
    magnitude_image: Image.Image
    mean_grad: float
    max_grad: float
    edge_density_pct: float


@dataclass
class IntegralResult:
    region: Tuple[int, int, int, int]
    pixel_count: int
    total_luminance: float
    mean_luminance: float
    mean_rgb: Tuple[float, float, float]
    min_luminance: float
    max_luminance: float


@dataclass
class ContinuityResult:
    boundary_pixels: int
    mean_boundary_jump: float
    max_boundary_jump: float
    hole_tv_per_pixel: float
    valid_l1_error: float
    valid_mse: float
    valid_psnr_db: Optional[float]


def to_luminance(image: Image.Image) -> np.ndarray:
    """Convert PIL image to float32 grayscale intensity matrix I(x, y) in [0, 255]."""
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    return 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]


def _sobel_convolve(lum: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Sobel partial derivatives dI/dx and dI/dy using vectorized slicing.

    Sobel kernels (normalized by 1/8 so constant unit ramp gives derivative 1.0):
      Kx = (1/8) * [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
      Ky = (1/8) * [[-1, -2, -1], [0, 0, 0], [1, 2, 1]]
    """
    p = np.pad(lum, ((1, 1), (1, 1)), mode="edge")
    dx = (
        -p[:-2, :-2] + p[:-2, 2:]
        - 2.0 * p[1:-1, :-2] + 2.0 * p[1:-1, 2:]
        - p[2:, :-2] + p[2:, 2:]
    ) / 8.0
    dy = (
        -p[:-2, :-2] - 2.0 * p[:-2, 1:-1] - p[:-2, 2:]
        + p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
    ) / 8.0
    return dx.astype(np.float32), dy.astype(np.float32)


def _signed_derivative_to_image(deriv: np.ndarray) -> Image.Image:
    """Visualize signed partial derivative: 0 -> mid-gray, negative -> cool blue,
    positive -> warm amber."""
    scale = max(float(np.percentile(np.abs(deriv), 99)), 1.0)
    norm = np.clip(deriv / scale, -1.0, 1.0)
    h, w = norm.shape
    rgb = np.full((h, w, 3), 128.0, dtype=np.float32)
    pos = norm > 0
    neg = norm < 0
    rgb[pos, 0] = 128.0 + 127.0 * norm[pos]
    rgb[pos, 1] = 128.0 + 60.0 * norm[pos]
    rgb[pos, 2] = 128.0 - 110.0 * norm[pos]

    rgb[neg, 0] = 128.0 + 100.0 * norm[neg]
    rgb[neg, 1] = 128.0 - 20.0 * norm[neg]
    rgb[neg, 2] = 128.0 - 127.0 * norm[neg]
    return Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), mode="RGB")


def compute_gradients(image: Image.Image) -> GradientResult:
    """Compute partial derivatives dI/dx, dI/dy, gradient magnitude |grad I|,
    and visual maps."""
    lum = to_luminance(image)
    dx, dy = _sobel_convolve(lum)
    mag = np.sqrt(dx * dx + dy * dy)

    mag_scale = max(float(np.percentile(mag, 99.5)), 1.0)
    mag_u8 = np.clip((mag / mag_scale) * 255.0, 0, 255).astype(np.uint8)
    mag_img = Image.fromarray(mag_u8, mode="L").convert("RGB")

    edge_thresh = max(15.0, float(np.mean(mag) + np.std(mag)))
    edge_density = float(np.mean(mag > edge_thresh) * 100.0)

    return GradientResult(
        dx=dx,
        dy=dy,
        magnitude=mag,
        dx_image=_signed_derivative_to_image(dx),
        dy_image=_signed_derivative_to_image(dy),
        magnitude_image=mag_img,
        mean_grad=float(np.mean(mag)),
        max_grad=float(np.max(mag)),
        edge_density_pct=edge_density,
    )


def compute_region_integral(
    image: Image.Image,
    region: Optional[Tuple[int, int, int, int]] = None,
    mask: Optional[Image.Image] = None,
) -> IntegralResult:
    """Approximate the double integral Sum I(x, y) and Average Intensity = Sum / N
    over either a rectangular `region` (x1, y1, x2, y2), a binary `mask` (hole < 128),
    or the entire image."""
    rgb_arr = np.asarray(image.convert("RGB"), dtype=np.float64)
    lum = 0.299 * rgb_arr[..., 0] + 0.587 * rgb_arr[..., 1] + 0.114 * rgb_arr[..., 2]
    h, w = lum.shape

    if mask is not None and mask.size == image.size:
        m_arr = np.asarray(mask.convert("L"))
        sel = m_arr < 128
        if np.any(sel):
            ys, xs = np.where(sel)
            reg = (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
            vals = lum[sel]
            rgb_vals = rgb_arr[sel]
            return IntegralResult(
                region=reg,
                pixel_count=int(vals.size),
                total_luminance=float(np.sum(vals)),
                mean_luminance=float(np.mean(vals)),
                mean_rgb=(
                    float(np.mean(rgb_vals[:, 0])),
                    float(np.mean(rgb_vals[:, 1])),
                    float(np.mean(rgb_vals[:, 2])),
                ),
                min_luminance=float(np.min(vals)),
                max_luminance=float(np.max(vals)),
            )

    if region is not None:
        x1, y1, x2, y2 = region
        x1 = max(0, min(int(x1), w - 1))
        y1 = max(0, min(int(y1), h - 1))
        x2 = max(x1 + 1, min(int(x2), w))
        y2 = max(y1 + 1, min(int(y2), h))
    else:
        x1, y1, x2, y2 = 0, 0, w, h

    sub_lum = lum[y1:y2, x1:x2]
    sub_rgb = rgb_arr[y1:y2, x1:x2]
    return IntegralResult(
        region=(x1, y1, x2, y2),
        pixel_count=int(sub_lum.size),
        total_luminance=float(np.sum(sub_lum)),
        mean_luminance=float(np.mean(sub_lum)),
        mean_rgb=(
            float(np.mean(sub_rgb[..., 0])),
            float(np.mean(sub_rgb[..., 1])),
            float(np.mean(sub_rgb[..., 2])),
        ),
        min_luminance=float(np.min(sub_lum)),
        max_luminance=float(np.max(sub_lum)),
    )


def compute_continuity_and_error(
    original: Image.Image,
    edited: Image.Image,
    mask: Optional[Image.Image] = None,
) -> ContinuityResult:
    """Measure boundary continuity across the mask perimeter and valid-region
    reconstruction error (L1, MSE, PSNR) when dimensions match."""
    if original.size != edited.size:
        raise ValueError("Original and edited images must have identical dimensions for error metrics.")

    orig_rgb = np.asarray(original.convert("RGB"), dtype=np.float64)
    edit_rgb = np.asarray(edited.convert("RGB"), dtype=np.float64)
    edit_lum = to_luminance(edited).astype(np.float64)

    if mask is not None and mask.size == original.size:
        m = np.asarray(mask.convert("L"))
        hole = m < 128
    else:
        hole = np.any(np.abs(orig_rgb - edit_rgb) > 1.0, axis=2)

    valid = ~hole
    if np.any(valid):
        diff_valid = orig_rgb[valid] - edit_rgb[valid]
        l1 = float(np.mean(np.abs(diff_valid)))
        mse = float(np.mean(diff_valid ** 2))
    else:
        l1 = 0.0
        mse = 0.0

    psnr = float(20.0 * np.log10(255.0 / np.sqrt(mse))) if mse > 1e-10 else None

    # Find 4-connected boundary transitions between hole and valid pixels
    jumps = []
    if np.any(hole) and np.any(valid):
        h_diff = hole[:, 1:] != hole[:, :-1]
        if np.any(h_diff):
            jumps.append(np.abs(edit_lum[:, 1:][h_diff] - edit_lum[:, :-1][h_diff]))
        v_diff = hole[1:, :] != hole[:-1, :]
        if np.any(v_diff):
            jumps.append(np.abs(edit_lum[1:, :][v_diff] - edit_lum[:-1, :][v_diff]))

    if jumps:
        all_jumps = np.concatenate(jumps)
        b_count = int(all_jumps.size)
        b_mean = float(np.mean(all_jumps))
        b_max = float(np.max(all_jumps))
    else:
        b_count, b_mean, b_max = 0, 0.0, 0.0

    # Total Variation per pixel inside/around hole
    if np.any(hole):
        ys, xs = np.where(hole)
        y1, y2 = max(0, int(ys.min()) - 1), min(edit_lum.shape[0], int(ys.max()) + 2)
        x1, x2 = max(0, int(xs.min()) - 1), min(edit_lum.shape[1], int(xs.max()) + 2)
        patch = edit_lum[y1:y2, x1:x2]
    else:
        patch = edit_lum

    tv_x = np.abs(patch[:, 1:] - patch[:, :-1]) if patch.shape[1] > 1 else np.array([0.0])
    tv_y = np.abs(patch[1:, :] - patch[:-1, :]) if patch.shape[0] > 1 else np.array([0.0])
    tv_per_px = float((np.sum(tv_x) + np.sum(tv_y)) / max(1, patch.size))

    return ContinuityResult(
        boundary_pixels=b_count,
        mean_boundary_jump=b_mean,
        max_boundary_jump=b_max,
        hole_tv_per_pixel=tv_per_px,
        valid_l1_error=l1,
        valid_mse=mse,
        valid_psnr_db=psnr,
    )


def geometry_two_points(p1: Tuple[float, float], p2: Tuple[float, float]) -> Dict[str, float]:
    """Analytical geometry calculations between two points P1(x1, y1) and P2(x2, y2)."""
    x1, y1 = p1
    x2, y2 = p2
    dx = x2 - x1
    dy = y2 - y1
    dist = float(np.hypot(dx, dy))
    angle_deg = float(np.rad2deg(np.arctan2(dy, dx)))
    return {
        "x1": x1,
        "y1": y1,
        "x2": x2,
        "y2": y2,
        "dx": dx,
        "dy": dy,
        "distance": dist,
        "mid_x": (x1 + x2) / 2.0,
        "mid_y": (y1 + y2) / 2.0,
        "angle_deg": angle_deg,
    }


def extract_pixel_matrix_patch(
    image: Image.Image, center_x: int, center_y: int, radius: int = 2
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Return a (<=5x5) luminance submatrix centered around (center_x, center_y)."""
    lum = np.round(to_luminance(image)).astype(np.int32)
    h, w = lum.shape
    cx = max(0, min(int(center_x), w - 1))
    cy = max(0, min(int(center_y), h - 1))
    x1 = max(0, cx - radius)
    x2 = min(w, cx + radius + 1)
    y1 = max(0, cy - radius)
    y2 = min(h, cy + radius + 1)
    return lum[y1:y2, x1:x2], (x1, y1, x2, y2)
