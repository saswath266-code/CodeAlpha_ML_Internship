"""
Offline CNN (pure NumPy) for handwritten digits - no TensorFlow, no internet needed
===================================================================================
A Convolutional Neural Network written from scratch (Conv -> ReLU -> MaxPool -> Dense -> Dense -> Softmax,
trained with Adam) on the 8x8 handwritten-digit images bundled with scikit-learn (1,797 samples).

It proves the whole pipeline works anywhere and shows how a CNN works internally (good for the video!).
For the full MNIST model (99%+) use  train_cnn.py.

Run: python cnn_numpy_offline.py            (about 1 minute)
     python cnn_numpy_offline.py --gradcheck (verifies backpropagation numerically)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

OUT = Path("outputs"); OUT.mkdir(exist_ok=True)


# ------------------------------------------------------------------ layers
class Conv3x3:
    """3x3 convolution, stride 1, 'same' padding."""
    def __init__(self, c_in, c_out, rng):
        self.c_in, self.c_out = c_in, c_out
        self.W = rng.normal(0, np.sqrt(2.0 / (c_in * 9)), (c_in * 9, c_out))   # He init
        self.b = np.zeros(c_out)

    def forward(self, x):                               # x: (N, C, H, W)
        N, C, H, W = x.shape
        xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
        cols = np.empty((N, H, W, C, 3, 3), dtype=x.dtype)
        for i in range(3):
            for j in range(3):
                cols[:, :, :, :, i, j] = xp[:, :, i:i + H, j:j + W].transpose(0, 2, 3, 1)
        self.cols = cols.reshape(N * H * W, C * 9)
        self.shape = (N, C, H, W)
        out = self.cols @ self.W + self.b               # (N*H*W, F)
        return out.reshape(N, H, W, self.c_out).transpose(0, 3, 1, 2)

    def backward(self, dout):                           # dout: (N, F, H, W)
        N, C, H, W = self.shape
        d = dout.transpose(0, 2, 3, 1).reshape(N * H * W, self.c_out)
        self.dW = self.cols.T @ d
        self.db = d.sum(axis=0)
        dcols = (d @ self.W.T).reshape(N, H, W, C, 3, 3)
        dxp = np.zeros((N, C, H + 2, W + 2), dtype=dout.dtype)
        for i in range(3):
            for j in range(3):
                dxp[:, :, i:i + H, j:j + W] += dcols[:, :, :, :, i, j].transpose(0, 3, 1, 2)
        return dxp[:, :, 1:-1, 1:-1]

    params = property(lambda self: [("W", self.W, "dW"), ("b", self.b, "db")])


class ReLU:
    def forward(self, x): self.mask = x > 0; return x * self.mask
    def backward(self, d): return d * self.mask
    params = property(lambda self: [])


class MaxPool2:
    def forward(self, x):
        N, C, H, W = x.shape
        self.xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
        self.out = self.xr.max(axis=(3, 5))
        return self.out

    def backward(self, d):
        mask = (self.xr == self.out[:, :, :, None, :, None])
        mask = mask / mask.sum(axis=(3, 5), keepdims=True)          # split gradient evenly on ties
        dx = mask * d[:, :, :, None, :, None]
        N, C, h, _, w, _ = dx.shape
        return dx.reshape(N, C, h * 2, w * 2)
    params = property(lambda self: [])


class Flatten:
    def forward(self, x): self.shape = x.shape; return x.reshape(x.shape[0], -1)
    def backward(self, d): return d.reshape(self.shape)
    params = property(lambda self: [])


class Dense:
    def __init__(self, n_in, n_out, rng):
        self.W = rng.normal(0, np.sqrt(2.0 / n_in), (n_in, n_out)); self.b = np.zeros(n_out)
    def forward(self, x): self.x = x; return x @ self.W + self.b
    def backward(self, d):
        self.dW = self.x.T @ d; self.db = d.sum(axis=0); return d @ self.W.T
    params = property(lambda self: [("W", self.W, "dW"), ("b", self.b, "db")])


def softmax_cross_entropy(logits, y):
    z = logits - logits.max(axis=1, keepdims=True)
    p = np.exp(z); p /= p.sum(axis=1, keepdims=True)
    loss = -np.log(p[np.arange(len(y)), y] + 1e-12).mean()
    grad = p.copy(); grad[np.arange(len(y)), y] -= 1; grad /= len(y)
    return loss, grad, p


class CNN:
    def __init__(self, seed=42):
        rng = np.random.default_rng(seed)
        self.layers = [Conv3x3(1, 8, rng), ReLU(), MaxPool2(),          # 8x8 -> 4x4x8
                       Flatten(), Dense(4 * 4 * 8, 64, rng), ReLU(), Dense(64, 10, rng)]
        self.m, self.v, self.t = {}, {}, 0

    def forward(self, x):
        for l in self.layers: x = l.forward(x)
        return x

    def backward(self, d):
        for l in reversed(self.layers): d = l.backward(d)
        return d

    def adam_step(self, lr=2e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.t += 1
        for li, l in enumerate(self.layers):
            for name, p, gname in l.params:
                key = (li, name); g = getattr(l, gname)
                self.m[key] = b1 * self.m.get(key, 0) + (1 - b1) * g
                self.v[key] = b2 * self.v.get(key, 0) + (1 - b2) * g ** 2
                mh = self.m[key] / (1 - b1 ** self.t); vh = self.v[key] / (1 - b2 ** self.t)
                p -= lr * mh / (np.sqrt(vh) + eps)             # in-place update

    def predict_proba(self, x):
        logits = self.forward(x)
        z = np.exp(logits - logits.max(axis=1, keepdims=True))
        return z / z.sum(axis=1, keepdims=True)


# ----------------------------------------------------------------- gradient check
def gradient_check():
    rng = np.random.default_rng(0)
    net = CNN(seed=1)
    x = rng.random((4, 1, 8, 8)); y = np.array([0, 3, 5, 9])
    loss, g, _ = softmax_cross_entropy(net.forward(x), y); net.backward(g)
    worst = 0.0
    for li in (0, 4, 6):                                          # conv, dense, dense
        layer = net.layers[li]
        for name, p, gname in layer.params:
            analytic = getattr(layer, gname); idx = tuple(int(rng.integers(0, s)) for s in p.shape)
            old = p[idx]; h = 1e-5
            p[idx] = old + h; lp = softmax_cross_entropy(net.forward(x), y)[0]
            p[idx] = old - h; lm = softmax_cross_entropy(net.forward(x), y)[0]
            p[idx] = old
            num = (lp - lm) / (2 * h); ana = analytic[idx]
            rel = abs(num - ana) / max(1e-8, abs(num) + abs(ana))
            worst = max(worst, rel)
            print(f"layer {li} {name}{idx}: numeric={num:+.3e} analytic={ana:+.3e} rel.err={rel:.1e}")
    print("GRADIENT CHECK", "PASSED" if worst < 1e-4 else "FAILED", f"(worst rel. error {worst:.1e})")
    return worst < 1e-4


# ------------------------------------------------------------------------ main
def main(args):
    if args.gradcheck:
        raise SystemExit(0 if gradient_check() else 1)

    d = load_digits()
    X = (d.images / 16.0)[:, None, :, :]                     # (1797, 1, 8, 8) scaled to [0, 1]
    y = d.target
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    X_tr, X_va, y_tr, y_va = train_test_split(X_tr, y_tr, test_size=0.1, stratify=y_tr, random_state=42)
    print(f"train {len(X_tr)}  val {len(X_va)}  test {len(X_te)}")

    net, rng = CNN(seed=42), np.random.default_rng(42)
    hist = {"loss": [], "val_acc": []}
    best_val, best_state = 0.0, None
    for epoch in range(1, args.epochs + 1):
        order = rng.permutation(len(X_tr)); losses = []
        for s in range(0, len(order), 32):
            idx = order[s:s + 32]; xb = X_tr[idx]
            # light augmentation: random 1-pixel shifts
            xb = np.roll(xb, shift=(rng.integers(-1, 2), rng.integers(-1, 2)), axis=(2, 3))
            loss, g, _ = softmax_cross_entropy(net.forward(xb), y_tr[idx])
            net.backward(g); net.adam_step(); losses.append(loss)
        val_acc = accuracy_score(y_va, net.predict_proba(X_va).argmax(1))
        hist["loss"].append(np.mean(losses)); hist["val_acc"].append(val_acc)
        if val_acc >= best_val:
            best_val = val_acc
            best_state = [[p.copy() for _, p, _ in l.params] for l in net.layers]
        print(f"epoch {epoch:02d}  loss {np.mean(losses):.4f}  val_acc {val_acc:.4f}")

    for l, saved in zip(net.layers, best_state):                  # restore best weights
        for (_, p, _), s in zip(l.params, saved): p[...] = s

    y_pred = net.predict_proba(X_te).argmax(1)
    acc = accuracy_score(y_te, y_pred)
    report = classification_report(y_te, y_pred, digits=4)
    print(f"\nTEST accuracy: {acc:.4f}\n{report}")
    (OUT / "numpy_cnn_report.txt").write_text(f"Test accuracy: {acc:.4f}\n\n{report}")
    np.savez(Path("models") / "numpy_cnn_weights.npz",
             **{f"layer{i}_{n}": p for i, l in enumerate(net.layers) for n, p, _ in l.params})

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["loss"]); ax[0].set_title("Training loss"); ax[0].set_xlabel("epoch")
    ax[1].plot(hist["val_acc"]); ax[1].set_title("Validation accuracy"); ax[1].set_xlabel("epoch")
    plt.tight_layout(); plt.savefig(OUT / "numpy_cnn_training_curves.png", dpi=150); plt.close()

    plt.figure(figsize=(6, 5))
    sns.heatmap(confusion_matrix(y_te, y_pred), annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"NumPy CNN - confusion matrix (acc {acc:.3f})")
    plt.tight_layout(); plt.savefig(OUT / "numpy_cnn_confusion_matrix.png", dpi=150); plt.close()

    fig, axes = plt.subplots(2, 10, figsize=(13, 3.4))
    for a, i in zip(axes.ravel(), range(20)):
        a.imshow(X_te[i, 0], cmap="gray_r"); a.axis("off")
        a.set_title(f"P:{y_pred[i]}" + ("" if y_pred[i] == y_te[i] else f" (T:{y_te[i]})"),
                    fontsize=8, color="green" if y_pred[i] == y_te[i] else "red")
    plt.suptitle("Sample predictions"); plt.tight_layout()
    plt.savefig(OUT / "numpy_cnn_predictions.png", dpi=150); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--gradcheck", action="store_true")
    main(ap.parse_args())
