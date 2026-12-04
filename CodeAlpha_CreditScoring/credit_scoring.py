"""
CodeAlpha ML Internship - TASK 1: Credit Scoring Model
=======================================================
Predict an individual's creditworthiness from past financial data.

Models  : Logistic Regression, Decision Tree, Random Forest (+ Hist. Gradient Boosting)
Metrics : Accuracy, Precision, Recall, F1-Score, ROC-AUC
Run     : python credit_scoring.py
Options : --data my.csv --target my_target_column   (use your own dataset; target must be 0/1, 1 = good)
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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, classification_report)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from features import add_features
from generate_data import generate

warnings.filterwarnings("ignore")
SEED = 42
OUT = Path("outputs"); OUT.mkdir(exist_ok=True)
MODELS = Path("models"); MODELS.mkdir(exist_ok=True)


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    cat_pipe = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])


def make_models(X):
    def pipe(clf):
        return Pipeline([("prep", build_preprocessor(X)), ("clf", clf)])
    return {
        "Logistic Regression": pipe(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED)),
        "Decision Tree": pipe(DecisionTreeClassifier(max_depth=6, min_samples_leaf=50,
                                                     class_weight="balanced", random_state=SEED)),
        "Random Forest": pipe(RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                     class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=SEED)),
        "Hist Gradient Boosting": pipe(HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)),
    }


def evaluate(model, X, y):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": roc_auc_score(y, proba),
        "bad_borrower_recall": tn / (tn + fp) if (tn + fp) else float("nan"),
    }, proba, pred


def main(args):
    # ------------------------------------------------------------------ data
    if args.data:
        df = pd.read_csv(args.data)
        target = args.target
        if target not in df.columns:
            raise SystemExit(f"Target column '{target}' not found. Columns: {list(df.columns)}")
    else:
        target = "creditworthy"
        path = Path("data/credit_data.csv")
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            generate(10000, SEED).to_csv(path, index=False)
            print(f"Generated synthetic dataset -> {path}")
        df = pd.read_csv(path)

    print(f"Dataset: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"Class balance (1 = creditworthy): {df[target].mean():.2%}\n")

    y = df[target].astype(int)
    X = add_features(df.drop(columns=[target]))
    print(f"Features after engineering: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    # ------------------------------------------------------------ cross-val
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    models = make_models(X)
    print("\n5-fold cross-validation on training set (ROC-AUC):")
    cv_scores = {}
    for name, m in models.items():
        s = cross_val_score(m, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=1)
        cv_scores[name] = s.mean()
        print(f"  {name:<24s} {s.mean():.4f} +/- {s.std():.4f}")

    # ------------------------------------------- hyper-parameter tuning (RF)
    print("\nTuning Random Forest (RandomizedSearchCV) ...")
    search = RandomizedSearchCV(
        models["Random Forest"],
        {"clf__n_estimators": [200, 300, 500], "clf__max_depth": [6, 10, 14, None],
         "clf__min_samples_leaf": [3, 5, 10, 20], "clf__max_features": ["sqrt", 0.5]},
        n_iter=8, scoring="roc_auc", cv=3, random_state=SEED, n_jobs=1)
    search.fit(X_train, y_train)
    print(f"  best params: {search.best_params_}  (CV ROC-AUC {search.best_score_:.4f})")
    models["Random Forest (tuned)"] = search.best_estimator_
    cv_scores["Random Forest (tuned)"] = search.best_score_

    # ----------------------------------------------------------- fit & test
    rows, curves, preds = [], {}, {}
    for name, m in models.items():
        if name != "Random Forest (tuned)":      # tuned model is already refit on full training set
            m.fit(X_train, y_train)
        metrics, proba, pred = evaluate(m, X_test, y_test)
        rows.append({"model": name, "cv_roc_auc": cv_scores[name], **metrics})
        curves[name] = roc_curve(y_test, proba)
        preds[name] = pred
    results = pd.DataFrame(rows).round(4).sort_values("cv_roc_auc", ascending=False)
    results.to_csv(OUT / "model_comparison.csv", index=False)
    print("\nTEST-SET RESULTS (threshold 0.5):")
    print(results.to_string(index=False))

    # best model is chosen by CROSS-VALIDATION (not by test set -> no leakage)
    best_name = results.iloc[0]["model"]
    best = models[best_name]
    print(f"\nBest model (by CV ROC-AUC): {best_name}")
    print("\nClassification report:\n",
          classification_report(y_test, preds[best_name], target_names=["bad (0)", "good (1)"]))

    # ---------------------------------------------------------------- plots
    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(7, 6))
    for name, (fpr, tpr, _) in curves.items():
        auc = results.loc[results.model == name, "roc_auc"].iloc[0]
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Credit Scoring"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(OUT / "roc_curves.png", dpi=150); plt.close()

    cm = confusion_matrix(y_test, preds[best_name])
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Bad", "Good"], yticklabels=["Bad", "Good"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title(f"Confusion Matrix - {best_name}")
    plt.tight_layout(); plt.savefig(OUT / "confusion_matrix.png", dpi=150); plt.close()

    plt.figure(figsize=(5, 4))
    y.value_counts().sort_index().rename({0: "Bad", 1: "Good"}).plot(kind="bar", color=["#d9534f", "#5cb85c"])
    plt.title("Class distribution"); plt.ylabel("Count"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(OUT / "class_distribution.png", dpi=150); plt.close()

    print("Computing permutation importance ...")
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=5,
                                 random_state=SEED, n_jobs=1)
    imp_df = (pd.DataFrame({"feature": X.columns, "importance": imp.importances_mean})
              .sort_values("importance", ascending=False))
    imp_df.to_csv(OUT / "feature_importance.csv", index=False)
    top = imp_df.head(15).iloc[::-1]
    plt.figure(figsize=(8, 6))
    plt.barh(top["feature"], top["importance"], color="#337ab7")
    plt.xlabel("Drop in ROC-AUC when feature is shuffled"); plt.title("Top features")
    plt.tight_layout(); plt.savefig(OUT / "feature_importance.png", dpi=150); plt.close()
    print("Top 5 features:", ", ".join(imp_df.head(5)["feature"]))

    # ----------------------------------------------------------------- save
    joblib.dump({"model": best, "feature_columns": list(X.columns), "model_name": best_name},
                MODELS / "best_model.joblib")
    (OUT / "summary.json").write_text(json.dumps(
        {"best_model": best_name, "test_metrics": results.iloc[0].to_dict()}, indent=2, default=str))
    print(f"\nSaved model -> {MODELS/'best_model.joblib'}  | plots/metrics -> {OUT}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Credit scoring model")
    ap.add_argument("--data", default=None, help="Path to your own CSV (optional)")
    ap.add_argument("--target", default="creditworthy", help="Target column name for --data (1 = good credit)")
    main(ap.parse_args())
