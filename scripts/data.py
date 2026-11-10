import pandas as pd
from typing import List, Any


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