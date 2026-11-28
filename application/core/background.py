"""Foreground/background segmentation and background replacement engine.

Uses PyTorch + TorchVision DeepLabV3 (MobileNetV3-Large, COCO/VOC 21 classes)
for real semantic foreground segmentation, with an automatic border-contrast
saliency fallback when the subject is outside COCO classes or weights cannot be
fetched offline.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter, ImageOps
from torchvision import transforms
from torchvision.models.segmentation import (
    DeepLabV3_MobileNet_V3_Large_Weights,
    deeplabv3_mobilenet_v3_large,
)


class BackgroundSegmenter:
    """Separates foreground subjects from background and composites replacements."""

    def __init__(self, use_gpu: bool = False):
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")
        self._model = None
        self._preprocess = transforms.Compose(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )
        self.last_method = "Not run"

    def set_device(self, use_gpu: bool):
        if use_gpu and not torch.cuda.is_available():
            raise RuntimeError("No CUDA-capable GPU was detected on this machine.")
        self.device = torch.device("cuda" if use_gpu else "cpu")
        if self._model is not None:
            self._model.to(self.device)

    def _ensure_model(self):
        if self._model is not None:
            return
        weights = DeepLabV3_MobileNet_V3_Large_Weights.DEFAULT
        model = deeplabv3_mobilenet_v3_large(weights=weights)
        model.to(self.device)
        model.eval()
        self._model = model

    def segment_foreground(
        self,
        image: Image.Image,
        threshold: float = 0.45,
        feather_radius: float = 1.5,
    ) -> Tuple[Image.Image, Image.Image, str]:
        """Compute foreground alpha matte and RGBA foreground image.

        Returns:
            (rgba_foreground, mask_L_image, method_description)
        """
        rgb = image.convert("RGB")
        orig_w, orig_h = rgb.size

        fg_prob = None
        method = "DeepLabV3 MobileNetV3-Large (PyTorch)"
        try:
            self._ensure_model()
            fg_prob = self._predict_deeplab(rgb)
            fg_fraction = float(np.mean(fg_prob >= threshold))
            if fg_fraction < 0.008 or fg_fraction > 0.985:
                # Subject may not belong to the 20 COCO foreground classes
                fg_prob = self._saliency_fallback_prob(rgb)
                method = "Border-Contrast Saliency (non-COCO subject fallback)"
        except Exception:  # noqa: BLE001 - graceful offline/model-load fallback
            fg_prob = self._saliency_fallback_prob(rgb)
            method = "Border-Contrast Saliency (offline fallback)"

        self.last_method = method

        # Soft ramp around threshold for smooth anti-aliased alpha edges
        low = max(0.05, threshold - 0.12)
        high = min(0.95, threshold + 0.12)
        alpha_f = np.clip((fg_prob - low) / max(1e-4, high - low), 0.0, 1.0)
        alpha_u8 = (alpha_f * 255.0).astype(np.uint8)
        mask_img = Image.fromarray(alpha_u8, mode="L")

        if mask_img.size != (orig_w, orig_h):
            mask_img = mask_img.resize((orig_w, orig_h), Image.Resampling.BILINEAR)

        if feather_radius > 0.2:
            mask_img = mask_img.filter(ImageFilter.GaussianBlur(radius=float(feather_radius)))

        rgba = rgb.convert("RGBA")
        rgba.putalpha(mask_img)
        return rgba, mask_img, method

    def _predict_deeplab(self, rgb: Image.Image) -> np.ndarray:
        """Run DeepLabV3 inference and return P(foreground) in [0, 1] as (H, W) float32."""
        w, h = rgb.size
        max_dim = 520
        if max(w, h) > max_dim:
            scale = max_dim / max(w, h)
            resized = rgb.resize((max(32, int(w * scale)), max(32, int(h * scale))), Image.Resampling.BILINEAR)
        else:
            resized = rgb

        inp = self._preprocess(resized).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self._model(inp)["out"]  # (1, 21, h', w')
            probs = torch.softmax(logits, dim=1)
            # Class 0 is background; foreground probability = 1 - P(bg)
            fg = (1.0 - probs[:, 0:1, :, :]).clamp(0.0, 1.0)
            fg_full = F.interpolate(fg, size=(h, w), mode="bilinear", align_corners=False)
        return fg_full.squeeze().cpu().numpy().astype(np.float32)

    @staticmethod
    def _saliency_fallback_prob(rgb: Image.Image) -> np.ndarray:
        """Estimate foreground probability using distance from image-border color
        statistics combined with a mild spatial center prior."""
        w, h = rgb.size
        small = rgb.resize((min(256, w), min(256, h)), Image.Resampling.BILINEAR)
        arr = np.asarray(small, dtype=np.float32) / 255.0
        sh, sw, _ = arr.shape

        border = max(4, min(sh, sw) // 16)
        border_pixels = np.concatenate(
            [
                arr[:border, :, :].reshape(-1, 3),
                arr[-border:, :, :].reshape(-1, 3),
                arr[:, :border, :].reshape(-1, 3),
                arr[:, -border:, :].reshape(-1, 3),
            ],
            axis=0,
        )
        bg_median = np.median(border_pixels, axis=0)
        bg_std = np.maximum(np.std(border_pixels, axis=0), 0.06)

        # Normalized Mahalanobis-like color distance from border background
        dist = np.sqrt(np.sum(((arr - bg_median) / bg_std) ** 2, axis=2))
        prob = 1.0 - np.exp(-0.55 * np.maximum(0.0, dist - 1.2))

        yy, xx = np.mgrid[0:sh, 0:sw]
        center_weight = np.exp(
            -(((xx - sw / 2.0) / (sw * 0.55)) ** 2 + ((yy - sh / 2.0) / (sh * 0.55)) ** 2)
        )
        prob = np.clip(prob * (0.65 + 0.35 * center_weight), 0.0, 1.0)

        prob_img = Image.fromarray((prob * 255.0).astype(np.uint8), mode="L")
        if prob_img.size != (w, h):
            prob_img = prob_img.resize((w, h), Image.Resampling.BILINEAR)
        return np.asarray(prob_img, dtype=np.float32) / 255.0


def compose_background(
    foreground_rgba: Image.Image,
    mode: str = "transparent",
    solid_color: Tuple[int, int, int] = (255, 255, 255),
    bg_image: Optional[Image.Image] = None,
    original_image: Optional[Image.Image] = None,
    blur_radius: float = 12.0,
) -> Image.Image:
    """Composite extracted RGBA foreground onto transparent, solid color, custom image,
    or blurred original background."""
    fg = foreground_rgba.convert("RGBA")
    size = fg.size

    if mode == "transparent":
        return fg

    if mode == "color":
        bg = Image.new("RGBA", size, (*solid_color, 255))
        bg.alpha_composite(fg)
        return bg.convert("RGB")

    if mode == "image" and bg_image is not None:
        fitted = ImageOps.fit(bg_image.convert("RGB"), size, method=Image.Resampling.LANCZOS)
        bg = fitted.convert("RGBA")
        bg.alpha_composite(fg)
        return bg.convert("RGB")

    if mode == "blur" and original_image is not None:
        blurred = original_image.convert("RGB").resize(size, Image.Resampling.BILINEAR)
        blurred = blurred.filter(ImageFilter.GaussianBlur(radius=float(blur_radius)))
        bg = blurred.convert("RGBA")
        bg.alpha_composite(fg)
        return bg.convert("RGB")

    return fg
