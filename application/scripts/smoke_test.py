"""Headless sanity check for the inference pipeline -- no PyQt5/display
required. Useful in CI or when debugging "is it the model or the GUI?".

Run from the `application/` directory:
    .venv/Scripts/python.exe scripts/smoke_test.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PIL import Image, ImageDraw  # noqa: E402

from inference.engine import InpaintEngine  # noqa: E402

APP_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(APP_DIR, "models")
OUT_DIR = os.path.join(APP_DIR, "scripts", "smoke_test_out")


def build_synthetic_sample():
    """A simple synthetic photo + mask, so this script has no external
    asset dependency."""
    img = Image.new("RGB", (400, 300), (135, 206, 235))
    draw = ImageDraw.Draw(img)
    draw.rectangle([0, 220, 400, 300], fill=(34, 139, 34))
    draw.ellipse([300, 20, 360, 80], fill=(255, 223, 0))
    draw.rectangle([80, 120, 220, 220], fill=(178, 34, 34))
    draw.polygon([(80, 120), (150, 60), (220, 120)], fill=(101, 67, 33))

    mask = Image.new("L", img.size, 255)
    ImageDraw.Draw(mask).rectangle([100, 140, 200, 210], fill=0)
    return img, mask


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    engine = InpaintEngine(MODELS_DIR)

    models = engine.available_models()
    assert models, f"No .pth checkpoints found in {MODELS_DIR}"
    print(f"Found models: {models}")
    engine.load_model(models[0])
    print(f"Loaded {models[0]} on {engine.device}")

    image, mask = build_synthetic_sample()
    image.save(os.path.join(OUT_DIR, "input.png"))
    mask.save(os.path.join(OUT_DIR, "mask.png"))

    result = engine.predict(image, mask)
    assert result.size == image.size, "predict() must preserve the input resolution"
    result.save(os.path.join(OUT_DIR, "result.png"))

    print(f"OK -- wrote input/mask/result to {OUT_DIR}")


if __name__ == "__main__":
    main()
