"""Image pre-processing so photos/scans of handwriting look like MNIST digits
(white strokes on black background, 28x28, digit centred in a 20x20 box)."""
import numpy as np
from PIL import Image


def preprocess_image(path, size: int = 28) -> np.ndarray:
    """Return a float32 array shaped (size, size) with values in [0, 1]."""
    img = Image.open(path).convert("L")
    arr = np.asarray(img, dtype=np.float32) / 255.0

    # MNIST = light ink on dark paper. If the picture is dark ink on light paper, invert it.
    if arr.mean() > 0.5:
        arr = 1.0 - arr

    # stretch contrast, then crop to the bounding box of the ink
    arr = (arr - arr.min()) / max(arr.max() - arr.min(), 1e-6)
    ys, xs = np.where(arr > 0.25)
    if len(ys) == 0:
        raise ValueError(f"No handwriting found in {path} (image looks blank).")
    arr = arr[ys.min():ys.max() + 1, xs.min():xs.max() + 1]

    # resize longest side to 20 px keeping aspect ratio, then centre on a 28x28 canvas
    h, w = arr.shape
    scale = (size - 8) / max(h, w)
    new_h, new_w = max(1, round(h * scale)), max(1, round(w * scale))
    small = np.asarray(Image.fromarray((arr * 255).astype(np.uint8)).resize((new_w, new_h), Image.LANCZOS),
                       dtype=np.float32) / 255.0
    canvas = np.zeros((size, size), dtype=np.float32)
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top:top + new_h, left:left + new_w] = small
    return canvas
