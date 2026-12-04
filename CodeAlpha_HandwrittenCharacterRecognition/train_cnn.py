"""
CodeAlpha ML Internship - TASK 3: Handwritten Character Recognition (MNIST digits)
==================================================================================
Convolutional Neural Network (TensorFlow / Keras) trained on MNIST (60,000 train / 10,000 test).

Run:  python train_cnn.py                    (typically 99+ % test accuracy)
      python train_cnn.py --epochs 3         (quick smoke test)
MNIST is downloaded automatically by Keras the first time (needs internet once).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
MODELS = Path("models"); MODELS.mkdir(exist_ok=True)


def load_mnist():
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    x_train = np.expand_dims(x_train.astype("float32") / 255.0, -1)    # (60000, 28, 28, 1)
    x_test = np.expand_dims(x_test.astype("float32") / 255.0, -1)
    return x_train, y_train, x_test, y_test


def build_model() -> keras.Model:
    inputs = keras.Input(shape=(28, 28, 1))
    # Data augmentation: only active during training, switched off automatically at inference.
    x = layers.RandomRotation(0.06, fill_mode="constant", fill_value=0.0)(inputs)
    x = layers.RandomTranslation(0.08, 0.08, fill_mode="constant", fill_value=0.0)(x)
    x = layers.RandomZoom(0.1, fill_mode="constant", fill_value=0.0)(x)

    for filters in (32, 64):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.MaxPooling2D(2)(x)
        x = layers.Dropout(0.25)(x)

    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(10, activation="softmax")(x)
    return keras.Model(inputs, outputs, name="mnist_cnn")


def main(args):
    keras.utils.set_random_seed(SEED)
    x_train, y_train, x_test, y_test = load_mnist()
    print(f"Train: {x_train.shape}  Test: {x_test.shape}")

    model = build_model()
    model.summary()
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5),
        keras.callbacks.ModelCheckpoint(str(MODELS / "best_mnist_cnn.keras"), monitor="val_accuracy",
                                        save_best_only=True),
    ]
    history = model.fit(x_train, y_train, validation_split=0.1, epochs=args.epochs,
                        batch_size=args.batch_size, callbacks=callbacks, verbose=2)

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\nTEST accuracy: {test_acc:.4f}   TEST loss: {test_loss:.4f}")

    y_pred = np.argmax(model.predict(x_test, verbose=0), axis=1)
    report = classification_report(y_test, y_pred, digits=4)
    print(report)
    (OUT / "classification_report.txt").write_text(f"Test accuracy: {test_acc:.4f}\n\n{report}")

    model.save(str(MODELS / "mnist_cnn.keras"))

    # ---------------------------------------------------------------- plots
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(history.history["accuracy"], label="train"); ax[0].plot(history.history["val_accuracy"], label="validation")
    ax[0].set_title("Accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history.history["loss"], label="train"); ax[1].plot(history.history["val_loss"], label="validation")
    ax[1].set_title("Loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
    plt.tight_layout(); plt.savefig(OUT / "training_curves.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 6))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion matrix - MNIST test set")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    wrong = np.where(y_pred != y_test)[0][:20]
    if len(wrong):
        fig, axes = plt.subplots(2, 10, figsize=(14, 3.6))
        for a in axes.ravel():
            a.axis("off")
        for a, i in zip(axes.ravel(), wrong):
            a.imshow(x_test[i, :, :, 0], cmap="gray"); a.set_title(f"T:{y_test[i]} P:{y_pred[i]}", fontsize=8)
        plt.suptitle("Misclassified test digits (T = true, P = predicted)")
        plt.tight_layout(); plt.savefig(OUT / "misclassified_examples.png", dpi=150); plt.close()
    print(f"Saved model -> {MODELS/'mnist_cnn.keras'} ; plots -> {OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=128)
    main(ap.parse_args())
