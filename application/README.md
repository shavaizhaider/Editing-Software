# 🖼️ PaintnRemove — Desktop Application

Math-driven PyQt5 + PyTorch photo editor featuring AI Object Removal (`PConvUNet`), Pixel-Preserving Cropping, Background Segmentation (`DeepLabV3`), Non-Destructive Adjustments & Filters, Matrix Transforms, Before/After Comparison, and an interactive Calculus & Analytical Geometry Lab.

## 🏗️ Architecture

```
application/
  main.py                    # Entrypoint (imports torch before PyQt5)
  core/
    image_ops.py             # EXIF-aware loading, pixel-preserving crop, adjustments, 3x3 transforms, export
    background.py            # DeepLabV3 foreground segmentation (+ saliency fallback) & compositing
    math_ops.py              # Sobel dI/dx, dI/dy, |grad I|, integration, continuity, error & geometry math
  inference/
    engine.py                # Qt-independent PConvUNet inpainting engine
  pconv/
    model.py / loss.py       # Partial Convolution U-Net & InpaintingLoss
  gui/
    canvas.py                # Multi-mode canvas (Mask brush/shapes, Crop handles, 2-pt Ruler)
    compare_widget.py        # Before/After Slider, Side-by-Side, Original, Edited views
    adjustments.py           # Brightness, Contrast, Saturation, Sharpness, Grayscale, Filters
    crop_panel.py            # Aspect presets, exact (x1, y1, x2, y2) spinboxes, Apply/Cancel
    background_panel.py      # Foreground extraction & Transparent/Color/Image/Blur replacement
    transform_panel.py       # 3x3 affine matrix transforms (rotate/scale/translate/flip)
    math_panel.py            # Interactive Calculus & Analytical Geometry visualizations
    export_dialog.py         # Lossless PNG & quality-controlled JPEG export dialog
    inference_worker.py      # QThread async workers
    main_window.py           # Integrated MainWindow
  models/                    # Drop .pth checkpoints here (e.g., model.pth)
  scripts/smoke_test.py      # Headless inpainting sanity check
  tests/test_photo_editor.py # Automated unit & GUI integration tests
```

## 🛠️ Setup & Run

```bash
cd application
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux (or .venv\Scripts\activate on Windows)
pip install -r requirements.txt
python main.py
```

## 🧪 Tests

```bash
cd application
.venv/bin/python scripts/smoke_test.py
.venv/bin/python -m unittest discover -s tests -v
```
