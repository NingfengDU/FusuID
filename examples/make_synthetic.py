"""Draw the synthetic test images in this folder.

They are NOT fossils and the tool's answer for them is meaningless: they only let the whole program run, from loading
an image to the report, without copyrighted material.

    python examples/make_synthetic.py
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent


def spindle(w=560, h=280, whorls=6, seed=0):
    """Grey spindle with concentric whorls and fluted septa, on white."""
    rng = np.random.default_rng(seed)
    im = Image.new("L", (w, h), 255)
    d = ImageDraw.Draw(im)
    cx, cy = w / 2, h / 2
    for k in range(whorls, 0, -1):          # draw the whorls from the outside in
        a, b = 0.42 * w * k / whorls, 0.36 * h * k / whorls
        t = np.linspace(0, 2 * np.pi, 400)
        x = cx + a * np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.8
        y = cy + b * np.sin(t)
        d.polygon(list(zip(x, y)), fill=200 - 8 * k, outline=60)
        for s in np.linspace(-0.9, 0.9, 7 + 2 * k):   # septa: vertical lines with a slight random bend
            xs = cx + s * a
            d.line([(xs, cy - 0.85 * b * np.sqrt(1 - s * s)), (xs + rng.normal(0, 3), cy + 0.85 * b * np.sqrt(1 - s * s))], fill=90, width=2)
    d.ellipse([cx - 9, cy - 9, cx + 9, cy + 9], fill=40)
    return im.filter(ImageFilter.GaussianBlur(0.8))


def in_matrix(im, seed=1):
    """The same spindle in a noisy grey 'matrix', as in a thin-section photograph."""
    rng = np.random.default_rng(seed)
    a = np.asarray(im, np.float32)
    m = np.clip(150 + rng.normal(0, 25, a.shape), 0, 255)
    m = np.asarray(Image.fromarray(m.astype(np.uint8)).filter(ImageFilter.GaussianBlur(2)), np.float32)
    return Image.fromarray(np.where(a < 250, a, m).astype(np.uint8))


if __name__ == "__main__":
    s = spindle()
    s.save(HERE / "synthetic_on_white.png")
    in_matrix(s).save(HERE / "synthetic_in_matrix.png")
    print("written:", HERE / "synthetic_on_white.png", HERE / "synthetic_in_matrix.png")
