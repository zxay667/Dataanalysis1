from __future__ import annotations

from pathlib import Path
from typing import Dict, Any

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

from .util import get_logger

sns.set_theme(style="whitegrid", context="talk")


def _save_fig(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def fig_missingness(df: pd.DataFrame, out: Path) -> Path:
    miss_pct = df.isna().mean().sort_values(ascending=False) * 100
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=miss_pct.values, y=miss_pct.index, ax=ax, color="#4C72B0")
    ax.set_xlabel("Missing (%)")
    ax.set_ylabel("Column")
    ax.set_title("Missingness by Column")
    _save_fig(fig, out)
    return out


def fig_age_distribution(df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(data=df, x="age", kde=True, bins=30, color="#55A868", ax=ax)
    ax.set_title("Age Distribution")
    _save_fig(fig, out)
    return out


def fig_fare_box_by_class(df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="class", y="fare", palette="Set2", ax=ax)
    ax.set_title("Fare by Class")
    _save_fig(fig, out)
    return out


def fig_survival_rate_by_sex_class(df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(10, 6))
    tmp = (df.groupby(["sex", "class"])['survived'].mean().reset_index())
    sns.barplot(data=tmp, x="sex", y="survived", hue="class", ax=ax)
    ax.set_ylabel("Survival Rate")
    ax.set_title("Survival Rate by Sex and Class")
    _save_fig(fig, out)
    return out


def fig_correlation_heatmap(df: pd.DataFrame, out: Path) -> Path:
    num_df = df.select_dtypes(include=[np.number])
    corr = num_df.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", center=0, annot=False, ax=ax)
    ax.set_title("Correlation Heatmap (Numeric Features)")
    _save_fig(fig, out)
    return out


def optional_pairplot(df: pd.DataFrame, out: Path) -> Path:
    # Pairplot can be slow; keep a compact subset
    cols = [c for c in ["age", "fare", "sibsp", "parch", "survived"] if c in df.columns]
    if len(cols) < 2:
        return out
    g = sns.pairplot(df[cols].dropna(), hue="survived", corner=True, diag_kind="hist")
    g.fig.suptitle("Pairplot (subset)", y=1.02)
    out.parent.mkdir(parents=True, exist_ok=True)
    g.savefig(out, dpi=130)
    plt.close(g.fig)
    return out


def generate_all_figures_and_tables(df: pd.DataFrame, fig_dir: Path, tbl_dir: Path) -> Dict[str, Any]:
    log = get_logger("eda")
    outputs: Dict[str, Any] = {"figures": {}, "tables": {}}

    # Figures
    outputs["figures"]["missingness"] = fig_missingness(df, fig_dir / "missingness.png")
    if "age" in df.columns:
        outputs["figures"]["age_distribution"] = fig_age_distribution(df, fig_dir / "age_distribution.png")
    if set(["class", "fare"]).issubset(df.columns):
        outputs["figures"]["fare_by_class"] = fig_fare_box_by_class(df, fig_dir / "fare_by_class.png")
    if set(["sex", "class", "survived"]).issubset(df.columns):
        outputs["figures"]["survival_by_sex_class"] = fig_survival_rate_by_sex_class(df, fig_dir / "survival_by_sex_class.png")
    outputs["figures"]["corr_heatmap"] = fig_correlation_heatmap(df, fig_dir / "corr_heatmap.png")
    # Optional heavy plot
    try:
        outputs["figures"]["pairplot_subset"] = optional_pairplot(df, fig_dir / "pairplot_subset.png")
    except Exception as e:
        log.warning(f"Pairplot generation skipped: {e}")

    # Tables
    desc_num = df.select_dtypes(include=[np.number]).describe().T
    desc_cat = df.select_dtypes(exclude=[np.number]).describe(include='all').T
    survival_by_sex_class = None
    if set(["sex", "class", "survived"]).issubset(df.columns):
        survival_by_sex_class = (df.groupby(["sex", "class"])['survived']
                                   .agg(['mean', 'count']).reset_index())
        survival_by_sex_class.to_csv(tbl_dir / "survival_by_sex_class.csv", index=False)

    desc_num.to_csv(tbl_dir / "describe_numeric.csv")
    desc_cat.to_csv(tbl_dir / "describe_categorical.csv")

    outputs["tables"]["describe_numeric"] = tbl_dir / "describe_numeric.csv"
    outputs["tables"]["describe_categorical"] = tbl_dir / "describe_categorical.csv"
    if survival_by_sex_class is not None:
        outputs["tables"]["survival_by_sex_class"] = tbl_dir / "survival_by_sex_class.csv"

    return outputs
