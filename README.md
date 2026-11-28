# PaintnRemove — Math-Driven Image Editing

**AI-Based Object Removal, Image Inpainting, Pixel-Preserving Cropping, Background Editing, and Calculus & Analytical Geometry Visualization.**

PaintnRemove is a PyQt5 and PyTorch desktop photo-editing application originally built around Partial Convolution Inpainting (`PConvUNet`), upgraded into a complete math-driven image editing platform for Calculus and Analytical Geometry.

---

## Project Objectives

- Provide a unified, non-destructive desktop photo editor supporting PNG, JPG, and JPEG images of arbitrary resolutions and aspect ratios.
- Preserve existing AI object removal (`PConvUNet`) while guaranteeing exact pixel preservation on unmasked regions and during cropping.
- Demonstrate real **Calculus**, **Analytical Geometry**, and **Linear Algebra** operations directly on live user images rather than static slides.

---

## Main Features

1. **Image Upload & Preview**:
   - Open via dialog or drag-and-drop (`PNG`, `JPG`, `JPEG`, `BMP`, `WEBP`), with EXIF orientation correction, alpha transparency preservation, Recent Files menu, and graceful error handling for invalid/corrupted files.
2. **AI Object Removal & Inpainting (`PConvUNet`)**:
   - Freehand brush, Rectangle, Ellipse, and Eraser mask tools at native image resolution with adjustable brush size, live cursor preview, Undo/Redo (25 steps), and Clear Mask.
   - Asynchronous PyTorch inference (`QThread`) with CPU/CUDA GPU toggle and multi-checkpoint support (`application/models/*.pth`).
   - Exact compositing keeps every pixel outside the mask bit-for-bit identical to the input.
3. **Pixel-Preserving Cropping (Zero Resampling)**:
   - Interactive crop rectangle with 8 draggable corner/edge handles, inside-box dragging, aspect ratio presets (`Free`, `1:1`, `4:3`, `3:2`, `16:9`), and exact integer `(x₁, y₁, x₂, y₂)` spinboxes.
   - Extracts `arr[y₁:y₂, x₁:x₂]` directly from the source image without resizing, interpolation, smoothing, or JPEG recompression.
4. **Background Editing & Replacement**:
   - Real PyTorch/TorchVision **DeepLabV3 (MobileNetV3-Large)** foreground segmentation (with automatic border-contrast saliency fallback for non-COCO objects or offline execution).
   - Replace background with **Transparent (RGBA PNG)**, **Solid Color**, **Custom Uploaded Image**, or **Blurred Original Background**, with adjustable threshold, edge feathering, live preview, Apply, and Cancel.
5. **Non-Destructive Adjustments & Filters**:
   - Real-time sliders for **Brightness**, **Contrast**, **Saturation**, **Sharpness**, **Grayscale** toggle, and **Basic Filters** (`None`, `Sepia`, `Warm`, `Cool`, `Invert`, `Soft Blur`, `Sharpen`, `Detail Boost`) with Apply, Cancel, and Reset.
6. **Original vs Edited Comparison**:
   - Interactive **Before / After Wipe Slider**, **Side-by-Side** comparison, **Original Only**, and **Edited Only** views. Maintains the original image strictly separate from all edits.
7. **High-Quality Export**:
   - Lossless **PNG** export (recommended, preserves RGBA transparency) and **JPEG** export (configurable quality 50–100 and alpha flatten background) at exact image dimensions, verified on write.
8. **Interactive Math Lab & Matrix Transforms**:
   - Live visualization of Sobel partial derivatives $\partial I/\partial x$, $\partial I/\partial y$, and gradient magnitude $|\nabla I|$.
   - Discrete integration $\sum I(x,y)$ and average intensity $\bar{I} = \sum I / N$ over Full Image, Crop Box, or Mask Region.
   - Mask-boundary intensity continuity jumps, hole Total Variation, and valid-pixel L1/MSE/PSNR metrics.
   - Interactive **2-Point Distance Ruler**, live pixel $(x,y)$ + RGB inspector, $5\times 5$ luminance matrix slice, and $3\times 3$ homogeneous affine matrix transforms (rotation, scaling, translation, flip).

---

## Technology Stack

- **Language**: Python 3.11+
- **GUI Framework**: PyQt5 (`>=5.15`)
- **Deep Learning**: PyTorch (`>=2.2`), TorchVision (`>=0.17`) — `PConvUNet` for inpainting, `DeepLabV3_MobileNet_V3_Large` for foreground segmentation
- **Image Processing & Numerics**: Pillow (`>=10.0`), NumPy (`>=1.26`)

---

## Installation & Running

### 1. Create a virtual environment and install dependencies

```bash
cd application
python3 -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

*(If using `uv`: `uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.txt`)*

### 2. Model Weights (`application/models/model.pth`)

Ensure `application/models/model.pth` is the full 321 MB checkpoint (not a 134-byte Git LFS pointer). If Git LFS was not pulled:

```bash
git lfs pull
```

### 3. Launch the Desktop Application

```bash
cd application
.venv/bin/python main.py
```

*(On Windows, `main.py` intentionally imports `torch` before `PyQt5` to avoid DLL conflicts.)*

---

## Mathematical Concepts Implemented

1. **Partial Derivatives & Image Gradients (`application/core/math_ops.py`)**:
   - Treats grayscale luminance $I(x, y) = 0.299R + 0.587G + 0.114B$ as a 2D scalar field.
   - Computes normalized $3\times 3$ Sobel partial derivatives $\partial I/\partial x$, $\partial I/\partial y$, and $|\nabla I| = \sqrt{(\partial I/\partial x)^2 + (\partial I/\partial y)^2}$ and renders live gradient/edge maps.
2. **Limits & Continuity**:
   - Evaluates 4-connected intensity jumps $|\Delta I|$ across the mask boundary $\partial \Omega$ and per-pixel Total Variation inside the dilated hole region. Notes honestly that neural `PConvUNet` outputs are discrete pixel approximations rather than strictly continuous $C^0/C^1$ functions.
3. **Gradient-Based Optimization**:
   - Documents the actual composite loss in `application/pconv/loss.py` (`valid` L1, `hole` L1, VGG-16 `perc`, Gram-matrix `style`, and `tv` Total Variation) optimized during training in `inpainting/trainer.py`, and computes live valid-region L1, MSE, and PSNR between Original and Edited images.
4. **Integration**:
   - Approximates $\iint_\Omega I(x, y)\,dx\,dy \approx \sum_{(x,y)\in\Omega} I(x,y)$ and computes $\bar{I} = \frac{1}{N}\sum_{(x,y)\in\Omega} I(x,y)$ over user-selected regions.
5. **Analytical Geometry**:
   - Maps widget coordinates to native pixel coordinates, displays $(x, y)$, crop bounds $(x_1, y_1)\to(x_2, y_2)$ with $W = x_2 - x_1$, $H = y_2 - y_1$, diagonal $\sqrt{W^2 + H^2}$, and a 2-point Euclidean distance ruler $d = \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2}$.
6. **Linear Algebra**:
   - Inspects the $H\times W\times C$ pixel matrix and a $5\times 5$ submatrix around the cursor, and applies explicit $3\times 3$ homogeneous affine matrices $M = T(c_x+t_x, c_y+t_y)\,R(\theta)\,S(s_x, s_y)\,T(-c_x, -c_y)$ for supported rotation, scaling, translation, and flipping.

---

## Pixel-Preserving Cropping Guarantee

In `application/core/image_ops.py` (`pixel_preserving_crop`):
- Coordinates are clamped to integers within $[0, W]\times[0, H]$.
- Pixels are extracted via direct NumPy array slicing `arr[y1:y2, x1:x2]`.
- No `resize()`, `thumbnail()`, interpolation, or JPEG recompression occurs during cropping.
- Exporting via **PNG** preserves exact uint8 pixel values and RGBA alpha losslessly.

---

## Testing

Run the headless inpainting smoke test and the full automated test suite from `application/`:

```bash
.venv/bin/python scripts/smoke_test.py
.venv/bin/python -m unittest discover -s tests -v
```

---

## Known Limitations

- `PConvUNet` runs inference internally at $256\times 256$ and upsamples only inside the masked hole; very large or detailed holes may appear softer inside the inpainted region while unmasked pixels remain sharp at full resolution.
- `DeepLabV3_MobileNet_V3_Large` is trained on 20 COCO foreground classes; non-COCO objects automatically fall back to border-contrast saliency estimation, and first-time DeepLabV3 execution requires network access (or cached `~/.cache/torch/` weights).
- Very large images (>25 MP) may take noticeable time during CPU gradient or segmentation passes.

---

## Project Attribution

Based on the open-source **PaintnRemove / Sneaky Sketchers** repository (Apache 2.0 License — see [NOTICE](NOTICE) and [LICENSE](LICENSE)), extended for **Calculus & Analytical Geometry: Math-Driven Image Editing**.
