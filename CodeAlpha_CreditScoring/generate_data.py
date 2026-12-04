"""
generate_data.py
----------------
Creates a realistic *synthetic* credit dataset (no internet / no download needed).

Why synthetic?  Real credit data is confidential. Public sets (e.g. Kaggle
"Give Me Some Credit", UCI German Credit) require a login or download.
This generator produces the same kind of columns (income, debts, payment
history ...) so the full pipeline can run anywhere. You can also train on a
real CSV:  python credit_scoring.py --data your_file.csv --target your_target_column

Target column  : creditworthy  (1 = good / will repay, 0 = bad / will default)
"""
import argparse
import numpy as np
import pandas as pd


def generate(n_samples: int = 10000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(41, 12, n_samples), 21, 75).round()
    annual_income = np.clip(rng.lognormal(np.log(48000), 0.55, n_samples), 12000, 400000).round(-2)
    employment_years = np.clip((age - 21) * rng.uniform(0.15, 0.95, n_samples), 0, 45).round(1)
    credit_history_years = np.clip((age - 18) * rng.uniform(0.1, 0.9, n_samples), 0, 50).round(1)

    home_ownership = rng.choice(["RENT", "MORTGAGE", "OWN", "OTHER"], n_samples, p=[0.42, 0.38, 0.17, 0.03])
    loan_purpose = rng.choice(
        ["debt_consolidation", "home_improvement", "car", "education", "medical", "business", "other"],
        n_samples, p=[0.30, 0.15, 0.17, 0.10, 0.08, 0.08, 0.12])

    existing_debt = (annual_income * rng.beta(2, 5, n_samples) * 1.2).round(-1)
    loan_amount = np.clip(annual_income * rng.uniform(0.05, 0.6, n_samples), 1000, 100000).round(-2)
    savings_balance = np.clip(annual_income * rng.exponential(0.15, n_samples), 0, 300000).round(-1)
    num_credit_cards = np.clip(rng.poisson(3.2, n_samples), 0, 12)
    credit_utilization = np.clip(rng.beta(2, 3.2, n_samples), 0, 1.2).round(3)
    num_inquiries_6m = np.clip(rng.poisson(1.3, n_samples), 0, 10)

    # hidden "financial discipline" trait -> drives payment behaviour (not observed directly)
    discipline = rng.normal(0, 1, n_samples)
    late_payments_12m = np.clip(rng.poisson(np.exp(0.2 - 0.7 * discipline)), 0, 15)
    missed_payments_total = np.clip(rng.poisson(np.exp(-0.3 - 0.6 * discipline) * (1 + credit_history_years / 20)), 0, 25)

    # ---- true default risk (logistic) ----
    dti = existing_debt / annual_income
    lti = loan_amount / annual_income
    z = (-3.9
         + 2.2 * dti + 1.8 * lti
         + 1.6 * credit_utilization
         + 0.35 * late_payments_12m + 0.10 * missed_payments_total
         + 0.18 * num_inquiries_6m
         - 0.045 * credit_history_years - 0.03 * employment_years
         - 0.9 * np.log1p(savings_balance / annual_income)
         + 0.4 * (home_ownership == "RENT") - 0.35 * (home_ownership == "OWN")
         + 0.3 * (loan_purpose == "business") + 0.25 * (loan_purpose == "medical")
         + rng.normal(0, 0.5, n_samples))
    z = 1.55 * z + 1.2        # amplify signal / set ~25% default rate (residual noise keeps AUC realistic)
    p_default = 1 / (1 + np.exp(-z))
    default = (rng.uniform(size=n_samples) < p_default).astype(int)

    df = pd.DataFrame({
        "age": age, "annual_income": annual_income, "employment_years": employment_years,
        "home_ownership": home_ownership, "loan_purpose": loan_purpose,
        "loan_amount": loan_amount, "existing_debt": existing_debt,
        "savings_balance": savings_balance, "credit_history_years": credit_history_years,
        "num_credit_cards": num_credit_cards, "credit_utilization": credit_utilization,
        "late_payments_12m": late_payments_12m, "missed_payments_total": missed_payments_total,
        "num_inquiries_6m": num_inquiries_6m,
        "creditworthy": 1 - default,
    })

    # realistic missing values (to demonstrate imputation)
    for col, frac in [("annual_income", 0.02), ("employment_years", 0.03), ("credit_history_years", 0.02)]:
        df.loc[rng.uniform(size=n_samples) < frac, col] = np.nan
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", default="data/credit_data.csv")
    a = ap.parse_args()
    d = generate(a.n)
    d.to_csv(a.out, index=False)
    print(f"Saved {len(d)} rows to {a.out}  |  good-credit rate = {d['creditworthy'].mean():.2%}")
