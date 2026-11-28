"""Interactive Calculus & Analytical Geometry Lab panel.

Computes and visualizes real mathematical quantities on the active image:
  * Partial derivatives dI/dx, dI/dy, and Sobel gradient magnitude |grad I|
  * Discrete double integration (total & mean intensity over region/mask/full)
  * Boundary continuity & Total Variation + L1/MSE/PSNR optimization metrics
  * Analytical geometry (pixel coordinates, 2-point Euclidean distance)
  * Linear algebra (H x W x C pixel intensity matrix slice)
"""
from __future__ import annotations

from typing import Optional, Tuple

from PIL import Image
from PyQt5 import QtCore, QtGui, QtWidgets

from core.math_ops import (
    GradientResult,
    compute_continuity_and_error,
    compute_gradients,
    compute_region_integral,
    extract_pixel_matrix_patch,
    geometry_two_points,
)
from gui.canvas import pil_to_qimage


class MathPanel(QtWidgets.QWidget):
    requestRulerMode = QtCore.pyqtSignal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._grad_result: Optional[GradientResult] = None
        self._last_cursor: Tuple[int, int] = (0, 0)
        self._last_ruler: Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]] = (None, None)

        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)

        body = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(body)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(10)
        scroll.setWidget(body)

        # Header action
        top_row = QtWidgets.QHBoxLayout()
        self.compute_btn = QtWidgets.QPushButton("Recompute Calculus & Gradient Maps")
        self.compute_btn.setObjectName("primaryButton")
        top_row.addWidget(self.compute_btn)
        self.ruler_btn = QtWidgets.QPushButton("2-Point Distance Ruler")
        self.ruler_btn.setToolTip("Switch canvas to Ruler mode to measure Euclidean distance")
        self.ruler_btn.clicked.connect(self.requestRulerMode.emit)
        top_row.addWidget(self.ruler_btn)
        layout.addLayout(top_row)

        # A. Calculus: Partial Derivatives & Gradients
        grad_group = QtWidgets.QGroupBox("A. Calculus: Partial Derivatives (∂I/∂x, ∂I/∂y) & Gradients")
        grad_layout = QtWidgets.QVBoxLayout(grad_group)
        ctrl = QtWidgets.QHBoxLayout()
        ctrl.addWidget(QtWidgets.QLabel("Visualization:"))
        self.grad_mode = QtWidgets.QComboBox()
        self.grad_mode.addItem("Gradient Magnitude |∇I| (Edges)", "mag")
        self.grad_mode.addItem("Partial Derivative ∂I/∂x (Horizontal)", "dx")
        self.grad_mode.addItem("Partial Derivative ∂I/∂y (Vertical)", "dy")
        self.grad_mode.currentIndexChanged.connect(self._refresh_gradient_preview)
        ctrl.addWidget(self.grad_mode, 1)
        grad_layout.addLayout(ctrl)

        self.grad_preview = QtWidgets.QLabel("Load an image and click Recompute to visualize gradients.")
        self.grad_preview.setAlignment(QtCore.Qt.AlignCenter)
        self.grad_preview.setMinimumHeight(180)
        self.grad_preview.setStyleSheet("background: #141519; border: 1px solid #37383f; border-radius: 6px;")
        grad_layout.addWidget(self.grad_preview)

        self.grad_stats = QtWidgets.QLabel("")
        self.grad_stats.setObjectName("mathReadout")
        self.grad_stats.setWordWrap(True)
        grad_layout.addWidget(self.grad_stats)
        layout.addWidget(grad_group)

        # D. Calculus: Integration
        int_group = QtWidgets.QGroupBox("B. Calculus: Discrete Integration & Mean Intensity")
        int_layout = QtWidgets.QVBoxLayout(int_group)
        reg_row = QtWidgets.QHBoxLayout()
        reg_row.addWidget(QtWidgets.QLabel("Integration Domain Ω:"))
        self.region_combo = QtWidgets.QComboBox()
        self.region_combo.addItem("Full Image", "full")
        self.region_combo.addItem("Current Crop Box", "crop")
        self.region_combo.addItem("Painted Mask Region", "mask")
        reg_row.addWidget(self.region_combo, 1)
        int_layout.addLayout(reg_row)

        self.integral_label = QtWidgets.QLabel("")
        self.integral_label.setObjectName("mathReadout")
        self.integral_label.setWordWrap(True)
        int_layout.addWidget(self.integral_label)
        layout.addWidget(int_group)

        # B & C. Limits, Continuity & Optimization
        cont_group = QtWidgets.QGroupBox("C. Limits, Continuity & Gradient-Based Optimization")
        cont_layout = QtWidgets.QVBoxLayout(cont_group)
        self.continuity_label = QtWidgets.QLabel("")
        self.continuity_label.setObjectName("mathReadout")
        self.continuity_label.setWordWrap(True)
        cont_layout.addWidget(self.continuity_label)
        layout.addWidget(cont_group)

        # E & F. Analytical Geometry & Linear Algebra
        geom_group = QtWidgets.QGroupBox("D. Analytical Geometry & Linear Algebra (Pixel Matrix)")
        geom_layout = QtWidgets.QVBoxLayout(geom_group)
        self.geom_label = QtWidgets.QLabel("")
        self.geom_label.setObjectName("mathReadout")
        self.geom_label.setWordWrap(True)
        geom_layout.addWidget(self.geom_label)
        layout.addWidget(geom_group)

        layout.addStretch(1)
        self.setEnabled(False)

    def update_analysis(
        self,
        original: Optional[Image.Image],
        edited: Optional[Image.Image],
        mask: Optional[Image.Image],
        crop_rect: Optional[Tuple[int, int, int, int]],
    ):
        target = edited or original
        if target is None:
            self.setEnabled(False)
            return
        self.setEnabled(True)

        # 1. Partial Derivatives
        self._grad_result = compute_gradients(target)
        self._refresh_gradient_preview()
        self.grad_stats.setText(
            "Sobel Operators: ∂I/∂x ≈ (I * Kx)/8,  ∂I/∂y ≈ (I * Ky)/8,  |∇I| = √((∂I/∂x)² + (∂I/∂y)²)\n"
            f"Mean |∇I| = {self._grad_result.mean_grad:.2f}   |   "
            f"Max |∇I| = {self._grad_result.max_grad:.2f}   |   "
            f"Strong Edge Pixels = {self._grad_result.edge_density_pct:.2f}%"
        )

        # 2. Integration
        domain = self.region_combo.currentData()
        if domain == "crop" and crop_rect is not None:
            integ = compute_region_integral(target, region=crop_rect)
        elif domain == "mask" and mask is not None:
            integ = compute_region_integral(target, mask=mask)
        else:
            integ = compute_region_integral(target)

        rx1, ry1, rx2, ry2 = integ.region
        mr, mg, mb = integ.mean_rgb
        self.integral_label.setText(
            f"Domain Ω = [{rx1}, {rx2}) × [{ry1}, {ry2})   (N = {integ.pixel_count:,} pixels)\n"
            f"∬_Ω I(x,y) dx dy ≈ Σ I(x,y) = {integ.total_luminance:,.1f}\n"
            f"Average Intensity Ī = (Σ I) / N = {integ.mean_luminance:.2f} / 255   "
            f"(RGB̄ = {mr:.1f}, {mg:.1f}, {mb:.1f})"
        )

        # 3. Continuity & Optimization
        if original is not None and edited is not None and original.size == edited.size:
            cont = compute_continuity_and_error(original, edited, mask=mask)
            psnr_str = f"{cont.valid_psnr_db:.2f} dB" if cont.valid_psnr_db is not None else "∞ (identical)"
            self.continuity_label.setText(
                f"Boundary Continuity across ∂Ω ({cont.boundary_pixels} edge pairs):\n"
                f"  Mean |ΔI| across mask boundary = {cont.mean_boundary_jump:.2f}   |   "
                f"Max |ΔI| = {cont.max_boundary_jump:.2f}\n"
                f"  Hole Region Total Variation / px = {cont.hole_tv_per_pixel:.2f}\n"
                f"Valid-Region Reconstruction (unmasked pixels): L1 = {cont.valid_l1_error:.4f}, "
                f"MSE = {cont.valid_mse:.4f}, PSNR = {psnr_str}\n"
                f"Note: PConvUNet (pconv/loss.py) was trained by minimizing L_valid + 6·L_hole + "
                f"0.05·L_perc + 120·L_style + 0.1·L_tv via gradient backpropagation. "
                f"Neural outputs are discrete approximations, not strictly C⁰/C¹ continuous."
            )
        else:
            self.continuity_label.setText(
                "Run Inpainting or compare same-sized Original/Edited images to measure boundary "
                "intensity jumps across ∂Ω and valid-pixel L1/MSE/PSNR.\n"
                "In pconv/loss.py, Total Variation loss penalizes Σ|I(x+1,y)-I(x,y)| + |I(x,y+1)-I(x,y)| "
                "on the dilated hole boundary to encourage smooth transitions."
            )

        # 4. Geometry & Matrix Patch
        self._refresh_geometry_text(target, crop_rect)

    def update_live_geometry(
        self,
        image: Optional[Image.Image],
        cursor_xy: Tuple[int, int],
        ruler_pts: Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]],
        crop_rect: Optional[Tuple[int, int, int, int]],
    ):
        self._last_cursor = cursor_xy
        self._last_ruler = ruler_pts
        if image is not None:
            self._refresh_geometry_text(image, crop_rect)

    def _refresh_geometry_text(
        self,
        image: Image.Image,
        crop_rect: Optional[Tuple[int, int, int, int]],
    ):
        w, h = image.size
        cx, cy = self._last_cursor
        if cx == 0 and cy == 0:
            cx, cy = w // 2, h // 2
        patch, (px1, py1, px2, py2) = extract_pixel_matrix_patch(image, cx, cy, radius=2)
        rows = ["  [" + " ".join(f"{val:3d}" for val in row) + "]" for row in patch]

        p1, p2 = self._last_ruler
        if p1 is not None and p2 is not None:
            g = geometry_two_points(p1, p2)
            ruler_str = (
                f"Ruler: P₁({g['x1']:.1f}, {g['y1']:.1f}) → P₂({g['x2']:.1f}, {g['y2']:.1f})  |  "
                f"d = √(Δx²+Δy²) = {g['distance']:.2f} px  (θ = {g['angle_deg']:.1f}°)"
            )
        else:
            ruler_str = "Ruler: Select '2-Point Distance Ruler' and drag on the canvas to measure d."

        crop_str = ""
        if crop_rect is not None:
            x1, y1, x2, y2 = crop_rect
            crop_str = f"Crop Box: ({x1}, {y1})→({x2}, {y2}), W={x2-x1}, H={y2-y1}\n"

        channels = len(image.getbands())
        self.geom_label.setText(
            f"Image Matrix Shape: {h} × {w} × {channels} (uint8)  |  Native↔Display: x_nat = (x_disp - off_x) / scale\n"
            f"{crop_str}{ruler_str}\n"
            f"5×5 Luminance Submatrix I(x,y) around ({cx},{cy}) [{px1}:{px2}, {py1}:{py2}]:\n"
            + "\n".join(rows)
        )

    def _refresh_gradient_preview(self):
        if self._grad_result is None:
            return
        mode = self.grad_mode.currentData()
        if mode == "dx":
            img = self._grad_result.dx_image
        elif mode == "dy":
            img = self._grad_result.dy_image
        else:
            img = self._grad_result.magnitude_image
        qimg = pil_to_qimage(img)
        pix = QtGui.QPixmap.fromImage(qimg).scaled(
            max(220, self.grad_preview.width() - 8),
            200,
            QtCore.Qt.KeepAspectRatio,
            QtCore.Qt.SmoothTransformation,
        )
        self.grad_preview.setPixmap(pix)
