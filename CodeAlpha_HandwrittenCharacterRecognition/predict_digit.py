"""Recognise handwritten digits in your own images with the trained Keras CNN.

python predict_digit.py my_digit.png other_digit.jpg
Tips: write ONE dark digit on white paper, photograph/scan it, crop close. Dark-on-light is auto-inverted.
"""
import argparse
import numpy as np
from tensorflow import keras

from image_utils import preprocess_image

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--model", default="models/mnist_cnn.keras")
    a = ap.parse_args()

    model = keras.models.load_model(a.model)
    for path in a.images:
        try:
            x = preprocess_image(path)[None, :, :, None]
        except ValueError as e:
            print(e); continue
        probs = model.predict(x, verbose=0)[0]
        top3 = np.argsort(probs)[::-1][:3]
        print(f"{path}: predicted digit = {top3[0]}  (confidence {probs[top3[0]]:.1%})  "
              f"| top-3: " + ", ".join(f"{d}:{probs[d]:.1%}" for d in top3))
