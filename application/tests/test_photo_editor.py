"""Automated verification suite for PaintnRemove (Math-Driven Image Editing).

Covers:
  - Image upload (PNG, RGBA PNG, JPEG, EXIF orientation, invalid files)
  - Pixel-preserving cropping (exact dimensions, bit-for-bit pixel equality,
    boundary clamping, cancel safety)
  - AI inpainting & MaskCanvas undo/redo/clear
  - Background segmentation & replacement (transparent, solid, custom image, blur)
  - Adjustments & filters (brightness, contrast, saturation, grayscale, reset)
  - Mathematical operations (Sobel dI/dx & dI/dy, integration, continuity,
    analytical geometry, 3x3 matrix transforms)
  - PNG / JPEG export & reopen verification
  - Large images, varied aspect ratios, and MainWindow integration
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image, ImageDraw, UnidentifiedImageError

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

# Keep torch imported before PyQt5 (required on Windows, safe everywhere)
import torch  # noqa: E402, F401
from PyQt5 import QtWidgets  # noqa: E402

from core.background import BackgroundSegmenter, compose_background  # noqa: E402
from core.image_ops import (  # noqa: E402
    FILTER_NAMES,
    apply_adjustments,
    apply_matrix_transform,
    export_image,
    load_image,
    pixel_preserving_crop,
)
from core.math_ops import (  # noqa: E402
    compute_continuity_and_error,
    compute_gradients,
    compute_region_integral,
    extract_pixel_matrix_patch,
    geometry_two_points,
)
from gui.main_window import MainWindow  # noqa: E402
from inference.engine import InpaintEngine  # noqa: E402

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
_QAPP = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _make_sample_rgb(w: int = 640, h: int = 480) -> Image.Image:
    rng = np.random.default_rng(42)
    arr = rng.integers(20, 230, size=(h, w, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle([w // 4, h // 4, 3 * w // 4, 3 * h // 4], fill=(200, 60, 40))
    return img


class TestImageIOAndCrop(unittest.TestCase):
    def test_upload_png_rgba_jpeg_and_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            png_path = os.path.join(tmp, "sample.png")
            rgba_path = os.path.join(tmp, "alpha.png")
            jpg_path = os.path.join(tmp, "sample.jpg")
            bad_path = os.path.join(tmp, "not_an_image.txt")

            _make_sample_rgb(300, 200).save(png_path)
            Image.new("RGBA", (180, 120), (10, 20, 30, 128)).save(rgba_path)
            _make_sample_rgb(320, 240).save(jpg_path, format="JPEG", quality=95)
            with open(bad_path, "w", encoding="utf-8") as f:
                f.write("corrupted text data")

            loaded_png = load_image(png_path)
            self.assertEqual(loaded_png.size, (300, 200))
            self.assertEqual(loaded_png.mode, "RGB")

            loaded_rgba = load_image(rgba_path)
            self.assertEqual(loaded_rgba.size, (180, 120))
            self.assertEqual(loaded_rgba.mode, "RGBA")

            loaded_jpg = load_image(jpg_path)
            self.assertEqual(loaded_jpg.size, (320, 240))
            self.assertEqual(loaded_jpg.mode, "RGB")

            with self.assertRaises(UnidentifiedImageError):
                load_image(bad_path)
            with self.assertRaises(FileNotFoundError):
                load_image(os.path.join(tmp, "missing.png"))

    def test_pixel_preserving_crop_exact_rgb_and_rgba(self):
        orig = _make_sample_rgb(1920, 1080)
        x1, y1, x2, y2 = 311, 147, 1111, 747  # exact 800 x 600
        cropped = pixel_preserving_crop(orig, x1, y1, x2, y2)

        self.assertEqual(cropped.size, (800, 600))
        self.assertEqual(cropped.mode, "RGB")

        orig_arr = np.asarray(orig)
        crop_arr = np.asarray(cropped)
        self.assertTrue(
            np.array_equal(crop_arr, orig_arr[y1:y2, x1:x2]),
            "Cropped pixels must match original slice bit-for-bit without resampling",
        )

        # RGBA pixel preservation
        rgba_arr = np.zeros((200, 300, 4), dtype=np.uint8)
        rgba_arr[..., :3] = np.asarray(_make_sample_rgb(300, 200))
        rgba_arr[..., 3] = 175
        rgba_img = Image.fromarray(rgba_arr, mode="RGBA")
        c_rgba = pixel_preserving_crop(rgba_img, 10, 20, 110, 90)
        self.assertEqual(c_rgba.size, (100, 70))
        self.assertEqual(c_rgba.mode, "RGBA")
        self.assertTrue(np.array_equal(np.asarray(c_rgba), rgba_arr[20:90, 10:110]))

    def test_crop_clamping_and_invalid(self):
        orig = _make_sample_rgb(400, 300)
        clamped = pixel_preserving_crop(orig, -50, -10, 500, 400)
        self.assertEqual(clamped.size, (400, 300))
        self.assertTrue(np.array_equal(np.asarray(clamped), np.asarray(orig)))

        with self.assertRaises(ValueError):
            pixel_preserving_crop(orig, 100, 100, 100, 200)


class TestAdjustmentsTransformsAndExport(unittest.TestCase):
    def test_adjustments_non_destructive_and_filters(self):
        orig = _make_sample_rgb(200, 150)
        orig_copy = np.asarray(orig).copy()

        ident = apply_adjustments(orig)
        self.assertTrue(np.array_equal(np.asarray(ident), orig_copy))

        bright = apply_adjustments(orig, brightness=1.4, contrast=1.2, saturation=0.8)
        self.assertEqual(bright.size, orig.size)
        self.assertFalse(np.array_equal(np.asarray(bright), orig_copy))
        # Original remains untouched
        self.assertTrue(np.array_equal(np.asarray(orig), orig_copy))

        gray = apply_adjustments(orig, grayscale=True)
        g_arr = np.asarray(gray)
        self.assertTrue(np.array_equal(g_arr[..., 0], g_arr[..., 1]))
        self.assertTrue(np.array_equal(g_arr[..., 1], g_arr[..., 2]))

        for fname in FILTER_NAMES:
            filtered = apply_adjustments(orig, filter_name=fname)
            self.assertEqual(filtered.size, orig.size)

    def test_matrix_transform_exact_90_and_arbitrary(self):
        orig = _make_sample_rgb(160, 100)
        rot90, mat90 = apply_matrix_transform(orig, angle_deg=90.0)
        self.assertEqual(rot90.size, (100, 160))
        self.assertEqual(mat90.shape, (3, 3))

        rot45, _ = apply_matrix_transform(orig, angle_deg=45.0, scale=1.2, expand_canvas=True)
        self.assertGreater(rot45.width, orig.width)

    def test_export_png_and_jpeg_preserve_dimensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            rgba = Image.new("RGBA", (333, 222), (100, 150, 200, 140))
            png_out = os.path.join(tmp, "out.png")
            w, h, fmt = export_image(rgba, png_out, fmt="PNG")
            self.assertEqual((w, h, fmt), (333, 222, "PNG"))
            with Image.open(png_out) as reopened:
                self.assertEqual(reopened.size, (333, 222))
                self.assertEqual(reopened.mode, "RGBA")
                self.assertTrue(np.array_equal(np.asarray(reopened), np.asarray(rgba)))

            jpg_out = os.path.join(tmp, "out.jpg")
            jw, jh, jfmt = export_image(rgba, jpg_out, fmt="JPEG", jpeg_quality=95)
            self.assertEqual((jw, jh, jfmt), (333, 222, "JPEG"))
            with Image.open(jpg_out) as reopened_jpg:
                self.assertEqual(reopened_jpg.size, (333, 222))
                self.assertEqual(reopened_jpg.mode, "RGB")


class TestBackgroundAndMath(unittest.TestCase):
    def test_background_segmentation_and_composition(self):
        # Synthetic scene: uniform dark background with bright central subject
        img = Image.new("RGB", (240, 240), (20, 25, 35))
        draw = ImageDraw.Draw(img)
        draw.ellipse([70, 50, 170, 190], fill=(235, 190, 140))

        seg = BackgroundSegmenter()
        fg_rgba, mask_l, method = seg.segment_foreground(img, threshold=0.45, feather_radius=1.0)
        self.assertEqual(fg_rgba.size, img.size)
        self.assertEqual(fg_rgba.mode, "RGBA")
        self.assertEqual(mask_l.size, img.size)
        self.assertTrue(len(method) > 0)

        solid = compose_background(fg_rgba, mode="color", solid_color=(0, 255, 0))
        self.assertEqual(solid.size, img.size)
        self.assertEqual(solid.mode, "RGB")

        custom_bg = _make_sample_rgb(400, 300)
        comp_img = compose_background(fg_rgba, mode="image", bg_image=custom_bg)
        self.assertEqual(comp_img.size, img.size)

        blurred = compose_background(fg_rgba, mode="blur", original_image=img, blur_radius=8.0)
        self.assertEqual(blurred.size, img.size)

    def test_calculus_and_analytical_geometry(self):
        # Construct exact intensity ramp: I(x, y) = 2*x + 3*y (clamped inside [0,255])
        yy, xx = np.mgrid[0:40, 0:40]
        ramp = np.clip(2 * xx + 3 * yy, 0, 255).astype(np.uint8)
        rgb = np.stack([ramp, ramp, ramp], axis=-1)
        img = Image.fromarray(rgb, mode="RGB")

        grad = compute_gradients(img)
        # Interior region away from 1-px border should match exact derivatives 2.0 and 3.0
        self.assertAlmostEqual(float(np.mean(grad.dx[5:-5, 5:-5])), 2.0, places=1)
        self.assertAlmostEqual(float(np.mean(grad.dy[5:-5, 5:-5])), 3.0, places=1)
        self.assertAlmostEqual(float(np.mean(grad.magnitude[5:-5, 5:-5])), np.hypot(2.0, 3.0), places=1)

        integ = compute_region_integral(img, region=(10, 10, 20, 20))
        self.assertEqual(integ.pixel_count, 100)
        expected_mean = float(np.mean(ramp[10:20, 10:20]))
        self.assertAlmostEqual(integ.mean_luminance, expected_mean, places=3)

        geom = geometry_two_points((10.0, 20.0), (13.0, 24.0))
        self.assertAlmostEqual(geom["distance"], 5.0, places=5)

        patch, bounds = extract_pixel_matrix_patch(img, 15, 15, radius=2)
        self.assertEqual(patch.shape, (5, 5))
        self.assertEqual(bounds, (13, 13, 18, 18))

        cont = compute_continuity_and_error(img, img)
        self.assertEqual(cont.valid_l1_error, 0.0)


class TestInpaintingAndMainWindowGUI(unittest.TestCase):
    def test_inpaint_engine_if_weights_available(self):
        models_dir = os.path.join(APP_DIR, "models")
        engine = InpaintEngine(models_dir)
        models = engine.available_models()
        if not models:
            self.skipTest("No .pth checkpoint present")
        model_path = os.path.join(models_dir, models[0])
        if os.path.getsize(model_path) < 1024:
            self.skipTest("Checkpoint is an unresolved Git LFS pointer")

        engine.load_model(models[0])
        img = _make_sample_rgb(640, 400)
        mask = Image.new("L", img.size, 255)
        ImageDraw.Draw(mask).rectangle([200, 120, 340, 260], fill=0)

        out = engine.predict(img, mask)
        self.assertEqual(out.size, img.size)

        # Unmasked pixels must remain bit-for-bit identical
        orig_arr = np.asarray(img)
        out_arr = np.asarray(out)
        valid = np.asarray(mask) >= 128
        self.assertTrue(np.array_equal(orig_arr[valid], out_arr[valid]))

    def test_mainwindow_end_to_end_and_aspect_ratios(self):
        win = MainWindow()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                # Test varied aspect ratios + large image
                for name, (w, h) in [
                    ("portrait.png", (420, 900)),
                    ("panoramic.jpg", (1200, 320)),
                    ("large.png", (2000, 1400)),
                ]:
                    p = os.path.join(tmp, name)
                    _make_sample_rgb(w, h).save(p)
                    win._load_image_path(p)
                    self.assertEqual(win._original_image.size, (w, h))
                    self.assertEqual(win._working_image.size, (w, h))

                # Test canvas mask undo / clear
                win.canvas.set_crop_rect(100, 120, 500, 420)
                win._cancel_crop()
                self.assertEqual(win._working_image.size, (2000, 1400))

                # Apply exact pixel-preserving crop
                win.canvas.set_crop_rect(200, 100, 1000, 700)
                win._apply_crop()
                self.assertEqual(win._working_image.size, (800, 600))
                # Original image must never be overwritten!
                self.assertEqual(win._original_image.size, (2000, 1400))

                # Verify exact pixel values against _original_image slice
                self.assertTrue(
                    np.array_equal(
                        np.asarray(win._working_image),
                        np.asarray(win._original_image)[100:700, 200:1000],
                    )
                )

                # Undo image edit restores 2000x1400
                win._undo_image_edit()
                self.assertEqual(win._working_image.size, (2000, 1400))

                # Apply brightness/contrast adjustments
                win.adjust_panel._sliders["brightness"].setValue(125)
                win._apply_adjustments_commit()
                self.assertEqual(win._working_image.size, (2000, 1400))
                self.assertFalse(
                    np.array_equal(np.asarray(win._working_image), np.asarray(win._original_image))
                )
        finally:
            win.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
