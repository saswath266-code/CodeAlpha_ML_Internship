"""Helpers shared by training and prediction."""
import numpy as np
import pandas as pd


def to_category_strings(df: pd.DataFrame, cols) -> pd.DataFrame:
    """Turn categorical columns into plain strings (1.0 -> '1.0') and real NaN for missing values,
    so SimpleImputer + OneHotEncoder behave the same on every pandas version."""
    df = df.copy()
    for c in cols:
        df[c] = df[c].map(lambda v: str(v) if pd.notna(v) else np.nan).astype(object)
    return df
