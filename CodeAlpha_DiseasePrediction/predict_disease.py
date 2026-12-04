"""Predict disease risk for new patients with the trained model.

python predict_disease.py                      -> uses data/sample_patients.csv (created during training)
python predict_disease.py --csv patients.csv   -> any CSV with the same feature columns used for training
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_utils import to_category_strings

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="data/sample_patients.csv")
    ap.add_argument("--model", default="models/best_model.joblib")
    a = ap.parse_args()

    if not Path(a.model).exists():
        raise SystemExit("Model not found - run `python disease_prediction.py` first.")
    bundle = joblib.load(a.model)
    df = pd.read_csv(a.csv, na_values=["?"])
    missing = [c for c in bundle["feature_columns"] if c not in df.columns]
    if missing:
        raise SystemExit(f"Input is missing columns: {missing}")
    X = df[bundle["feature_columns"]].copy()
    X = to_category_strings(X, bundle.get("categorical_columns", []))   # same treatment as in training
    proba = bundle["model"].predict_proba(X)[:, 1]
    out = pd.DataFrame({"disease_probability": proba.round(4),
                        "prediction": ["DISEASE LIKELY" if p >= 0.5 else "Healthy" for p in proba]})
    print(f"Dataset: {bundle['dataset']}  |  Model: {bundle['model_name']}")
    print(out.to_string())
    print("\nEducational project only - not a medical diagnosis.")
