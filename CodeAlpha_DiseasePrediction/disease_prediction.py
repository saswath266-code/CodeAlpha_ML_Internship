"""
CodeAlpha ML Internship - TASK 4: Disease Prediction from Medical Data
======================================================================
Predict the possibility of a disease from structured patient data.

Algorithms : Logistic Regression, SVM, Random Forest, XGBoost (falls back to
             sklearn Gradient Boosting if xgboost is not installed)
Datasets   : * breast_cancer     - UCI Breast Cancer Wisconsin (built in, works offline)  [default]
             * heart_cleveland   - UCI Heart Disease (file processed.cleveland.data)
             * custom            - ANY CSV (e.g. Pima Indians Diabetes) with --csv and --target

Examples
  python disease_prediction.py
  python disease_prediction.py --dataset heart_cleveland --csv processed.cleveland.data
  python disease_prediction.py --dataset custom --csv diabetes.csv --target Outcome
"""
import argparse
import json
import warnings
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from data_utils import to_category_strings
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:          # xgboost missing or failed to load
    HAS_XGB = False

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
MODELS = Path("models"); MODELS.mkdir(exist_ok=True)

CLEVELAND_COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
                  "exang", "oldpeak", "slope", "ca", "thal", "num"]
CLEVELAND_CATEGORICAL = ["sex", "cp", "fbs", "restecg", "exang", "slope", "thal"]


# ----------------------------------------------------------------------------- data
def load_data(args):
    """Returns X (DataFrame), y (0 = healthy, 1 = disease), dataset name, categorical columns."""
    if args.dataset == "breast_cancer":
        d = load_breast_cancer(as_frame=True)
        X = d.data.copy()
        y = (1 - d.target).astype(int)         # sklearn: 0 = malignant -> flip so 1 = disease (malignant)
        return X, y, "Breast Cancer (UCI Wisconsin)", []

    if not args.csv:
        raise SystemExit("--csv is required for this dataset.")

    if args.dataset == "heart_cleveland":
        df = pd.read_csv(args.csv, header=None, names=CLEVELAND_COLS, na_values=["?"])
        y = (df.pop("num") > 0).astype(int)    # 0 = no disease, 1-4 = disease
        df = to_category_strings(df, CLEVELAND_CATEGORICAL)
        return df, y, "Heart Disease (UCI Cleveland)", CLEVELAND_CATEGORICAL

    # custom CSV
    if not args.target:
        raise SystemExit("--target <column> is required with --dataset custom.")
    df = pd.read_csv(args.csv, na_values=["?", "NA", ""])
    if args.target not in df.columns:
        raise SystemExit(f"Target '{args.target}' not in columns: {list(df.columns)}")
    y = df.pop(args.target)
    if y.nunique() > 2 or args.binarize:
        y = (y > 0).astype(int)                # any positive value = disease
    elif y.dtype == object or str(y.dtype).startswith("str"):
        y = (y == sorted(y.unique())[-1]).astype(int)
    y = y.astype(int)
    cats = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    df = to_category_strings(df, cats)
    return df, y, Path(args.csv).stem, cats


def make_preprocessor(X, cat_cols):
    num_cols = [c for c in X.columns if c not in cat_cols]
    num = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    transformers = [("num", num, num_cols)]
    if cat_cols:
        cat = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore"))])
        transformers.append(("cat", cat, cat_cols))
    return ColumnTransformer(transformers)


# --------------------------------------------------------------------------- models
def model_zoo(X, cat_cols, pos_weight):
    """name -> (pipeline, small hyper-parameter grid)"""
    def pipe(clf):
        return Pipeline([("prep", make_preprocessor(X, cat_cols)), ("clf", clf)])

    zoo = {
        "Logistic Regression": (
            pipe(LogisticRegression(max_iter=5000, random_state=SEED)),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__class_weight": [None, "balanced"]}),
        "SVM (RBF)": (
            pipe(SVC(kernel="rbf", probability=True, random_state=SEED)),
            {"clf__C": [0.5, 1, 10], "clf__gamma": ["scale", 0.01, 0.05], "clf__class_weight": [None, "balanced"]}),
        "Random Forest": (
            pipe(RandomForestClassifier(random_state=SEED, n_jobs=-1)),
            {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 6, 12], "clf__min_samples_leaf": [1, 3]}),
    }
    if HAS_XGB:
        zoo["XGBoost"] = (
            pipe(XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=1, scale_pos_weight=pos_weight)),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [2, 4], "clf__learning_rate": [0.05, 0.1]})
    else:
        zoo["Gradient Boosting (XGBoost substitute)"] = (
            pipe(GradientBoostingClassifier(random_state=SEED)),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [2, 3], "clf__learning_rate": [0.05, 0.1]})
    return zoo


def test_metrics(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
        "recall_sensitivity": recall_score(y, pred, zero_division=0),
        "specificity": tn / (tn + fp) if (tn + fp) else float("nan"),
        "f1": f1_score(y, pred, zero_division=0), "roc_auc": roc_auc_score(y, proba),
        "false_negatives": int(fn), "false_positives": int(fp),
    }, proba, pred


# ----------------------------------------------------------------------------- main
def main(args):
    X, y, ds_name, cat_cols = load_data(args)
    print(f"Dataset : {ds_name}")
    print(f"Samples : {len(X)}   Features: {X.shape[1]}   Missing cells: {int(X.isna().sum().sum())}")
    print(f"Disease prevalence (1 = disease): {y.mean():.2%}\n")
    if not HAS_XGB:
        print("NOTE: xgboost not installed -> using sklearn GradientBoosting instead (pip install xgboost)\n")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    rows, fitted, curves, preds = [], {}, {}, {}
    for name, (pipe, grid) in model_zoo(X, cat_cols, pos_weight).items():
        print(f"Tuning {name} ...")
        gs = GridSearchCV(pipe, grid, scoring="roc_auc", cv=cv, n_jobs=1, refit=True)
        gs.fit(X_train, y_train)
        # unbiased CV estimate of the tuned model on the training data
        cvres = cross_validate(gs.best_estimator_, X_train, y_train, cv=cv,
                               scoring=["roc_auc", "recall", "accuracy"], n_jobs=1)
        m, proba, pred = test_metrics(gs.best_estimator_, X_test, y_test)
        rows.append({"model": name, "cv_roc_auc": cvres["test_roc_auc"].mean(),
                     "cv_recall": cvres["test_recall"].mean(), "cv_accuracy": cvres["test_accuracy"].mean(), **m})
        fitted[name] = gs.best_estimator_
        curves[name] = roc_curve(y_test, proba)
        preds[name] = pred
        print(f"   best params: {gs.best_params_}")

    res = pd.DataFrame(rows).round(4).sort_values(["cv_roc_auc", "cv_recall"], ascending=False)
    res.to_csv(OUT / "model_comparison.csv", index=False)
    print("\nRESULTS (CV = 5-fold on train set, rest = held-out 20% test set):")
    print(res.to_string(index=False))

    best_name = res.iloc[0]["model"]            # chosen by cross-validation, not by test set
    best = fitted[best_name]
    print(f"\nBest model (by CV ROC-AUC): {best_name}")
    print(classification_report(y_test, preds[best_name], target_names=["Healthy (0)", "Disease (1)"]))

    # ------------------------------------------------------------------ plots
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 6))
    for n, (fpr, tpr, _) in curves.items():
        plt.plot(fpr, tpr, label=f"{n} (AUC={res.loc[res.model == n, 'roc_auc'].iloc[0]:.3f})")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curves - {ds_name}"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(OUT / "roc_curves.png", dpi=150); plt.close()

    cm = confusion_matrix(y_test, preds[best_name], labels=[0, 1])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Healthy", "Disease"],
                yticklabels=["Healthy", "Disease"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    plt.figure(figsize=(9, 4.5))
    res.set_index("model")[["accuracy", "recall_sensitivity", "specificity", "roc_auc"]].plot(
        kind="bar", ax=plt.gca(), rot=15)
    plt.ylim(0.5, 1.02); plt.title("Model comparison (test set)"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(OUT / "model_comparison.png", dpi=150); plt.close()

    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=10,
                                 random_state=SEED, n_jobs=1)
    imp_df = pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean}
                          ).sort_values("importance", ascending=False)
    imp_df.to_csv(OUT / "feature_importance.csv", index=False)
    top = imp_df.head(12).iloc[::-1]
    plt.figure(figsize=(8, 5.5)); plt.barh(top["feature"], top["importance"], color="#c9302c")
    plt.xlabel("Drop in ROC-AUC when shuffled"); plt.title("Most important features")
    plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=150); plt.close()
    print("Top features:", ", ".join(imp_df.head(5)["feature"]))

    # ------------------------------------------------------------------- save
    joblib.dump({"model": best, "feature_columns": list(X.columns), "model_name": best_name,
                 "dataset": ds_name, "categorical_columns": cat_cols}, MODELS / "best_model.joblib")
    Path("data").mkdir(exist_ok=True)
    X_test.head(5).to_csv("data/sample_patients.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(
        {"dataset": ds_name, "best_model": best_name, "metrics": res.iloc[0].to_dict()}, indent=2, default=str))
    print(f"\nSaved model -> {MODELS/'best_model.joblib'} ; outputs -> {OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Disease prediction")
    ap.add_argument("--dataset", choices=["breast_cancer", "heart_cleveland", "custom"], default="breast_cancer")
    ap.add_argument("--csv", default=None, help="CSV path for heart_cleveland / custom datasets")
    ap.add_argument("--target", default=None, help="Target column for custom CSV")
    ap.add_argument("--binarize", action="store_true", help="Treat target > 0 as disease (custom CSV)")
    main(ap.parse_args())
