from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .util import get_logger


def _standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df


def _impute_age(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "age" in df.columns:
        # Grouped median by sex and pclass for reasonable imputation
        if set(["sex", "pclass"]).issubset(df.columns):
            med = df.groupby(["sex", "pclass"])['age'].transform('median')
            df['age'] = df['age'].fillna(med)
        # Fallback to global median
        df['age'] = df['age'].fillna(df['age'].median())
    return df


def _fill_modes(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            mode_val = df[c].mode(dropna=True)
            if not mode_val.empty:
                df[c] = df[c].fillna(mode_val.iloc[0])
    return df


def _drop_sparse(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = df.copy()
    for c in cols:
        if c in df.columns:
            df = df.drop(columns=[c])
    return df


def _winsorize_iqr(df: pd.DataFrame, col: str, k: float = 1.5) -> pd.DataFrame:
    df = df.copy()
    if col not in df.columns:
        return df
    s = df[col]
    if not np.issubdtype(s.dtype, np.number):
        return df
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    lo, hi = q1 - k * iqr, q3 + k * iqr
    df[col] = s.clip(lower=lo, upper=hi)
    return df


def _feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Family size and alone flag
    if set(["sibsp", "parch"]).issubset(df.columns):
        df['family_size'] = df['sibsp'].fillna(0) + df['parch'].fillna(0) + 1
        df['is_alone'] = (df['family_size'] == 1)
    # Fare per person
    if "fare" in df.columns and "family_size" in df.columns:
        denom = df['family_size'].replace(0, 1)
        df['fare_per_person'] = df['fare'] / denom
    # Age bands
    if "age" in df.columns:
        df['age_band'] = pd.cut(df['age'], bins=[0, 12, 18, 30, 45, 60, np.inf],
                                labels=['child', 'teen', 'young_adult', 'adult', 'middle_age', 'senior'],
                                include_lowest=True)
    return df


def _set_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in ["sex", "class", "embarked", "who", "adult_male", "alive", "alone", "deck", "embark_town", "age_band"]:
        if c in df.columns:
            try:
                df[c] = df[c].astype("category")
            except Exception:
                pass
    return df


def clean_titanic(df_raw: pd.DataFrame) -> pd.DataFrame:
    log = get_logger("clean")
    df = df_raw.copy()
    log.info(f"Initial shape: {df.shape}")

    # Standardize columns
    df = _standardize_columns(df)

    # Basic type coercions
    for c in ["survived", "pclass", "sibsp", "parch"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Handle missingness
    df = _impute_age(df)
    df = _fill_modes(df, ["embarked", "embark_town"])  # common small gaps

    # Drop extremely sparse columns (deck is very sparse in Titanic)
    df = _drop_sparse(df, ["deck"])  # optional: can be kept if needed

    # Remove duplicates
    before = len(df)
    df = df.drop_duplicates()
    log.info(f"Dropped {before - len(df)} duplicates")

    # Outlier handling (winsorize via IQR)
    df = _winsorize_iqr(df, "fare", k=1.5)

    # Feature engineering
    df = _feature_engineering(df)

    # Set categorical dtypes where appropriate
    df = _set_categoricals(df)

    # Final sanity: drop rows with critical missing values (if any remain)
    if "survived" in df.columns:
        df = df.dropna(subset=["survived"])

    log.info(f"Final shape: {df.shape}")
    return df
