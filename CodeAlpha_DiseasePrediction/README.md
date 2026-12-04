# CodeAlpha_DiseasePrediction
**CodeAlpha Machine Learning Internship – Task 4: Disease Prediction from Medical Data**

Predicts whether a patient has a disease from clinical measurements.
Default dataset: **UCI Breast Cancer Wisconsin (Diagnostic)** – 569 patients, 30 features (built into scikit-learn → works offline).
Target: 1 = malignant (disease), 0 = benign (healthy).

## Algorithms
Logistic Regression, **SVM (RBF)**, Random Forest and **XGBoost** (if `xgboost` is not installed the script automatically uses scikit-learn Gradient Boosting).
Each model is tuned with `GridSearchCV` (5-fold, ROC-AUC) inside a `Pipeline` (imputer → scaler → model), so there is no data leakage.
The best model is chosen by cross-validation, then evaluated once on a held-out 20 % test set.

## Run
```bash
pip install -r requirements.txt
python disease_prediction.py                       # breast cancer (default)
python predict_disease.py                          # predict for 5 sample patients

# other UCI datasets (download the file yourself, then):
python disease_prediction.py --dataset heart_cleveland --csv processed.cleveland.data
python disease_prediction.py --dataset custom --csv diabetes.csv --target Outcome     # e.g. Pima Indians Diabetes
```
Heart-disease file: https://archive.ics.uci.edu/dataset/45/heart+disease → `processed.cleveland.data`.
Diabetes (Pima) CSV is available on Kaggle (`Outcome` column). Missing values (`?`) are handled automatically.

## Results – Breast Cancer (test set, 114 patients; run without xgboost → Gradient Boosting used)
| Model | CV ROC-AUC | Accuracy | Precision | Recall (sensitivity) | Specificity | F1 | ROC-AUC |
|---|---|---|---|---|---|---|---|
| **Logistic Regression** (best by CV) | 0.996 | 0.965 | 0.975 | 0.929 | 0.986 | 0.951 | 0.996 |
| SVM (RBF) | 0.996 | 0.982 | 1.000 | 0.952 | 1.000 | 0.976 | 0.997 |
| Gradient Boosting | 0.994 | 0.965 | 1.000 | 0.905 | 1.000 | 0.950 | 0.993 |
| Random Forest | 0.989 | 0.965 | 1.000 | 0.905 | 1.000 | 0.950 | 0.994 |

Top features: worst symmetry, worst texture, worst concavity, mean concave points, worst concave points.
Plots and CSVs are in `outputs/`. Recall (sensitivity) is highlighted because in medicine missing a sick patient is the costly error.
**Educational project only – not a medical diagnosis.**
