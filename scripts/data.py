import pandas as pd
import numpy as np
from typing import List, Any

#========================================================
# Preprocessing helpers
#========================================================

def delete_irrelevant_columns(df : pd.DataFrame, columns : List[str]) -> pd.DataFrame :
    return df.drop(columns = columns)

def impute_median(df : pd.DataFrame, columns : List[str ]) -> pd.DataFrame :
    flags = df[columns].isna().add_suffix("_impute_flag")
    return df.fillna(df[columns].median()).join(flags)

def impute_arbirtrary(df : pd.DataFrame, columns : List[str], value : Any) -> pd.DataFrame :
    flags = df[columns].isna().add_suffix("_impute_flag")
    return df.fillna({c: value for c in columns}).join(flags)

def dummy_variables(df : pd.DataFrame, columns : List[str]) -> pd.DataFrame :
    return pd.get_dummies(df, columns=columns, prefix_sep="_is_")

def create_mean_df(df: pd.DataFrame, ID: list[str], col_to_mean: list[str]) -> pd.DataFrame:
    keys = [i for i in ID if i != "year"]
    others = [c for c in df.columns if c not in keys and c not in col_to_mean]

    agg = {c: "mean" for c in col_to_mean} | {c: "last" for c in others}
    return df.sort_values("year").groupby(keys).agg(agg).reset_index()

#========================================================
# Descriptive statistics functions
#========================================================

def describe_flows(s: pd.Series) -> pd.Series:
    """Compute summary statistics of a trade-flow series.

    Parameters
    ----------
    s : pd.Series
        Trade flows.

    Returns
    -------
    pd.Series
        Number of observations, share of zeros, mean, min, quantiles and max, indexed by statistic name.
    """
    q = s.quantile([.25, .5, .75, .9, .99])
    return pd.Series({
        "Observations": s.size,
        "Share of zeros": (s == 0).mean(),
        "Mean": s.mean(),
        "Min": s.min(),
        "P25": q[.25],
        "Median": q[.5],
        "P75": q[.75],
        "P90": q[.9],
        "P99": q[.99],
        "Max": s.max(),
    })

def concentration_curve(s: pd.Series) -> pd.DataFrame:
    """Compute the concentration curve of a flow series, pairs sorted by decreasing flow.

    Parameters
    ----------
    s : pd.Series
        Trade flows.

    Returns
    -------
    pd.DataFrame
        Columns `pairs` (cumulative share of pairs) and `value` (cumulative share
        of total value), starting at (0, 0).
    """
    v = np.sort(s.to_numpy())[::-1]
    return pd.DataFrame({
        "pairs": np.linspace(0, 1, len(v) + 1),
        "value": np.concatenate([[0], np.cumsum(v)]) / v.sum(),
    })