"""Feature engineering shared by training and prediction."""
import numpy as np
import pandas as pd


def _safe_div(a, b):
    """a / b with 0 or NaN denominators -> NaN (later imputed)."""
    b = b.replace(0, np.nan)
    return a / b


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create financial-ratio features. Only builds a feature if its inputs exist,
    so the pipeline also works with other credit datasets."""
    df = df.copy()
    cols = set(df.columns)

    if {"existing_debt", "annual_income"} <= cols:
        df["debt_to_income"] = _safe_div(df["existing_debt"], df["annual_income"])
    if {"loan_amount", "annual_income"} <= cols:
        df["loan_to_income"] = _safe_div(df["loan_amount"], df["annual_income"])
    if {"savings_balance", "loan_amount"} <= cols:
        df["savings_to_loan"] = _safe_div(df["savings_balance"], df["loan_amount"])
    if {"late_payments_12m", "missed_payments_total"} <= cols:
        df["delinquency_score"] = 2 * df["late_payments_12m"] + df["missed_payments_total"]
    if {"credit_history_years", "age"} <= cols:
        adult_years = (df["age"] - 18).clip(lower=1)
        df["credit_history_ratio"] = (df["credit_history_years"] / adult_years).clip(upper=1)
    if {"credit_utilization"} <= cols:
        df["high_utilization"] = (df["credit_utilization"] > 0.7).astype(int)
    if {"annual_income", "num_credit_cards"} <= cols:
        df["income_per_card"] = _safe_div(df["annual_income"], df["num_credit_cards"])

    return df.replace([np.inf, -np.inf], np.nan)


def probability_to_score(p_good):
    """Map probability of being creditworthy (0-1) to a 300-850 credit-score style value."""
    return np.round(300 + 550 * np.asarray(p_good, dtype=float)).astype(int)


def score_band(score: int) -> str:
    if score >= 750: return "Excellent"
    if score >= 700: return "Good"
    if score >= 640: return "Fair"
    if score >= 580: return "Poor"
    return "Very Poor"
