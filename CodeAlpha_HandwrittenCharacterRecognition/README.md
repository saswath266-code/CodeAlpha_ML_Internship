# CodeAlpha_HandwrittenCharacterRecognition
**CodeAlpha Machine Learning Internship – Task 3: Handwritten Character Recognition**

Identify handwritten digits with a **Convolutional Neural Network (CNN)**.

## What's inside
| File | Purpose |
|---|---|
| `train_cnn.py` | Main model: Keras CNN trained on **MNIST** (60k train / 10k test). Saves model, plots, report. |
| `predict_digit.py` | Recognise digits in **your own photos/scans** using the trained model. |
| `image_utils.py` | Converts your image to MNIST style (invert, crop, centre, 28×28). |
| `cnn_numpy_offline.py` | A CNN written from scratch in NumPy, trained on scikit-learn's digits. Works **offline, without TensorFlow**; includes a gradient check. |
| `outputs/` | Results of the offline NumPy CNN (accuracy 96.7 %, confusion matrix, curves). |

## Install & run
```bash
pip install -r requirements.txt

python train_cnn.py                       # MNIST CNN (downloads MNIST once, ~11 MB). Typically reaches ~99+ % test accuracy
python train_cnn.py --epochs 3            # quick test run
python predict_digit.py my_digit.png      # predict your own handwriting

python cnn_numpy_offline.py --gradcheck   # verify the hand-written backprop (PASSED, error ~1e-10)
python cnn_numpy_offline.py               # offline CNN, ~1 minute, 96.7 % accuracy on 8x8 digits
```
On a normal laptop CPU each epoch takes a few minutes; with a GPU or Google Colab it is much faster
(use `--epochs 8` on CPU if you are short on time).

## CNN architecture (train_cnn.py)
Input 28×28×1 → **augmentation** (rotation, shift, zoom; training only) →
[Conv32–BN–ReLU ×2 → MaxPool → Dropout .25] → [Conv64–BN–ReLU ×2 → MaxPool → Dropout .25] →
Flatten → Dense128 → Dropout .4 → Dense10 (softmax).
Adam optimiser, EarlyStopping, ReduceLROnPlateau and ModelCheckpoint callbacks.

## Results
* NumPy CNN on scikit-learn digits (tested here): **96.67 % test accuracy** – see `outputs/`.
* Keras CNN on MNIST: run `train_cnn.py`; it writes `outputs/classification_report.txt`, `training_curves.png`,
  `confusion_matrix.png` and `misclassified_examples.png`.

## Extending to letters / words
Use the **EMNIST** dataset (letters, 26 classes): change the last layer to `Dense(26)` (or 47/62 for balanced/byclass) and load
the data with `tensorflow_datasets` (`emnist/letters`). For whole words/sentences, add a CRNN (CNN + LSTM + CTC loss).
