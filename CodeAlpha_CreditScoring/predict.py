"""Score new applicants with the trained model.

python predict.py                         -> scores 3 built-in example applicants
python predict.py --csv new_people.csv    -> scores every row of your CSV (same columns as training data, no target)
"""
import argparse
import joblib
import pandas as pd

from features import add_features, probability_to_score, score_band

EXAMPLES = pd.DataFrame([
    dict(age=45, annual_income=95000, employment_years=15, home_ownership="MORTGAGE", loan_purpose="home_improvement",
         loan_amount=15000, existing_debt=12000, savings_balance=40000, credit_history_years=20, num_credit_cards=4,
         credit_utilization=0.15, late_payments_12m=0, missed_payments_total=0, num_inquiries_6m=0),
    dict(age=30, annual_income=42000, employment_years=5, home_ownership="RENT", loan_purpose="car",
         loan_amount=14000, existing_debt=15000, savings_balance=3000, credit_history_years=7, num_credit_cards=3,
         credit_utilization=0.55, late_payments_12m=1, missed_payments_total=2, num_inquiries_6m=2),
    dict(age=24, annual_income=22000, employment_years=1, home_ownership="RENT", loan_purpose="medical",
         loan_amount=12000, existing_debt=20000, savings_balance=200, credit_history_years=2, num_credit_cards=5,
         credit_utilization=0.95, late_payments_12m=5, missed_payments_total=6, num_inquiries_6m=6),
])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--model", default="models/best_model.joblib")
    a = ap.parse_args()

    bundle = joblib.load(a.model)
    raw = pd.read_csv(a.csv) if a.csv else EXAMPLES
    X = add_features(raw).reindex(columns=bundle["feature_columns"])
    p_good = bundle["model"].predict_proba(X)[:, 1]
    out = raw.copy()
    out["prob_creditworthy"] = p_good.round(4)
    out["credit_score"] = probability_to_score(p_good)
    out["band"] = [score_band(s) for s in out["credit_score"]]
    out["decision"] = ["APPROVE" if p >= 0.5 else "REVIEW / DECLINE" for p in p_good]
    print(f"Model: {bundle['model_name']}")
    print(out[["prob_creditworthy", "credit_score", "band", "decision"]].to_string())
    if a.csv:
        out.to_csv("outputs/predictions.csv", index=False)
        print("Saved outputs/predictions.csv")
