"""Framework-agnostic inpainting engine.

This module intentionally has no PyQt5 dependency. It wraps model
loading/switching, device selection, and prediction so the same code can be
driven by the desktop GUI, a CLI script, or (eventually) a web backend
without duplicating logic.
"""
import glob
import os

import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from pconv.model import PConvUNet

# The network was trained on 256x256 crops, so inference always happens at
# this resolution internally -- but predict() accepts and returns images at
# ANY resolution (see the resize/composite trick below).
MODEL_INPUT_SIZE = 256


class InpaintEngine:
    """Loads a PConvUNet checkpoint and fills masked regions in an image.

    Unlike the original app (hard-locked to 256x256 in/out), `predict()`
    accepts an image of any size: it downsamples for the network, then
    upsamples the network's output back to the original resolution and
    composites it only into the masked hole -- every pixel outside the mask
    stays bit-for-bit identical to the input.
    """

    def __init__(self, models_dir: str, use_gpu: bool = False):
        self.models_dir = models_dir
        self.model = None
        self.current_model_name = None
        self.device = torch.device("cuda" if (use_gpu and torch.cuda.is_available()) else "cpu")

    def gpu_available(self) -> bool:
        return torch.cuda.is_available()

    def set_device(self, use_gpu: bool):
        """Switch between CPU and GPU. Raises RuntimeError if a GPU was
        requested but none is available -- callers should catch this and
        fall back / warn the user rather than silently ignoring it."""
        if use_gpu and not torch.cuda.is_available():
            raise RuntimeError("No CUDA-capable GPU was detected on this machine.")
        new_device = torch.device("cuda" if use_gpu else "cpu")
        if new_device == self.device:
            return
        self.device = new_device
        if self.model is not None:
            self.model.to(self.device)

    def available_models(self):
        """List checkpoint filenames found in models_dir, so the UI can
        offer a picker instead of hardcoding a single file."""
        paths = sorted(glob.glob(os.path.join(self.models_dir, "*.pth")))
        return [os.path.basename(p) for p in paths]

    def load_model(self, name: str, layer_size: int = 7):
        path = os.path.join(self.models_dir, name)
        if not os.path.isfile(path):
            raise FileNotFoundError(f"Model checkpoint not found: {path}")
        if os.path.getsize(path) < 1024:
            with open(path, "rb") as f:
                header = f.read(64)
            if b"git-lfs.github.com" in header:
                raise RuntimeError(
                    f"Model checkpoint '{name}' is an unresolved Git LFS pointer (134 bytes). "
                    "Pull LFS files (`git lfs pull`) or download the full .pth weights."
                )

        model = PConvUNet(finetune=False, layer_size=layer_size)
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.to(self.device)
        model.eval()

        self.model = model
        self.current_model_name = name

    def predict(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        """Fill the masked region of `image`.

        image: an RGB PIL image, any size.
        mask:  a PIL image the same size as `image`. Pixels >= 128 are kept
               as-is; pixels < 128 are the "hole" to be filled in (matches
               the convention used throughout the original project).

        Returns an RGB PIL image at the SAME size as the input.
        """
        if self.model is None:
            raise RuntimeError("No model is loaded. Call load_model() first.")
        if image.size != mask.size:
            raise ValueError(f"Image size {image.size} and mask size {mask.size} must match.")

        orig_w, orig_h = image.size

        img_t = TF.to_tensor(image.convert("RGB")).unsqueeze(0)
        mask_bin = mask.convert("L").point(lambda x: 0 if x < 128 else 255, "1")
        mask_t = TF.to_tensor(mask_bin.convert("RGB")).unsqueeze(0)

        masked_input = img_t * mask_t

        # Downsample to the network's native resolution for inference.
        small_input = F.interpolate(masked_input, size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE),
                                     mode="bilinear", align_corners=False)
        small_mask = F.interpolate(mask_t, size=(MODEL_INPUT_SIZE, MODEL_INPUT_SIZE), mode="nearest")

        with torch.no_grad():
            raw_out, _ = self.model(small_input.to(self.device), small_mask.to(self.device))
        raw_out = raw_out.to(torch.device("cpu")).clamp(0.0, 1.0)

        # Upsample the network's output back to the original resolution and
        # composite it ONLY into the hole -- everywhere else keeps the
        # original, full-resolution pixels untouched.
        raw_out_full = F.interpolate(raw_out, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        out = mask_t * img_t + (1 - mask_t) * raw_out_full

        return TF.to_pil_image(out.squeeze(0).clamp(0.0, 1.0))
