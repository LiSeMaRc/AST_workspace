import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from typing import List, Any

#========================================================
# Preprocessing helpers
#========================================================

def delete_irrelevant_columns(df : pd.DataFrame, columns : List[str]) -> pd.DataFrame :
    return df.drop(columns = columns)


# Columns log-transformed into ln_<col> for the models
LOG_COLS = (["dist", "distcap", "distw_harmonic", "distw_arithmetic"]
            + [f"{v}_{s}" for v in ["gdp", "gdpcap", "entry_time", "entry_proc"] for s in ["o", "d"]])


def build_model_features(df: pd.DataFrame) -> pd.DataFrame:
    """Model features from a preprocessed file (Preprocessed2019.csv or PreprocessedAveraged20172019.csv).

    Adds, as in the method notebooks:
    - ln_<col> for LOG_COLS;
    - bilateral features gmt_diff, gatt_both, wto_both, eu_both;
    - id_o, id_d: integer country codes (alphabetical order, same list for both sides) for embeddings;
    - fe_o_<iso3>, fe_d_<iso3>: exporter and importer dummies, one reference country per side.
    """
    countries = np.sort(df["iso3_o"].unique())
    out = (
        df.join(np.log(df[LOG_COLS]).add_prefix("ln_"))
        .assign(
            gmt_diff=lambda d: (d["gmt_offset_2020_o"] - d["gmt_offset_2020_d"]).abs(),
            gatt_both=lambda d: d["gatt_o"] * d["gatt_d"],
            wto_both=lambda d: d["wto_o"] * d["wto_d"],
            eu_both=lambda d: d["eu_o"] * d["eu_d"],
            id_o=lambda d: pd.Categorical(d["iso3_o"], categories=countries).codes,
            id_d=lambda d: pd.Categorical(d["iso3_d"], categories=countries).codes,
        )
    )
    return out.join(pd.get_dummies(out[["iso3_o", "iso3_d"]], prefix=["fe_o", "fe_d"], drop_first=True, dtype=int))

def impute_median(df: pd.DataFrame, columns: List[str], medians: pd.Series | None = None):
    if medians is None:                      # fitting: compute medians on this df (the training set)
        medians = df[columns].median()
    flags = df[columns].isna().add_suffix("_impute_flag")
    return df.fillna(medians).join(flags), medians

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

def country_aggregates(flows: pd.DataFrame, side: str, gdp_col: str, target:str) -> pd.DataFrame:
    """Aggregate directed flows by exporter or by importer.

    Parameters
    ----------
    flows : pd.DataFrame
        Directed flows with TARGET, a boolean `zero` column and GDP columns.
    side : str
        Grouping column: "iso3_o" (exporters) or "iso3_d" (importers).
    gdp_col : str
        GDP column of the same side: "gdp_o" or "gdp_d".
    target : str
        Column of the flow value to aggregate.

    Returns
    -------
    pd.DataFrame
        One row per country with total trade value, share of zero flows and GDP.
    """
    return (flows
        .groupby(side)
        .agg(
            value=(target, "sum"),
            zero_share=("zero", "mean"),  # every country has 200 partners
            gdp=(gdp_col, "first"),       # unilateral variable, constant within country
        )
    )

def top_share(values: pd.Series, k: int) -> float:
    """Share of the total held by the k largest values.

    Parameters
    ----------
    values : pd.Series
        Non-negative values, one per country.
    k : int
        Number of largest values.

    Returns
    -------
    float
        Share of the total held by the k largest values.
    """
    return values.nlargest(k).sum() / values.sum()


def gini(values: pd.Series) -> float:
    """Gini coefficient (0 = equal, 1 = everything in one unit).

    Parameters
    ----------
    values : pd.Series
        Non-negative values, one per country.

    Returns
    -------
    float
        Gini coefficient, equal to 2 x area under the concentration curve - 1.
    """
    v = np.sort(values.to_numpy(dtype=float))
    n = v.size
    return 2 * np.sum(np.arange(1, n + 1) * v) / (n * v.sum()) - (n + 1) / n


def value_concentration(values: pd.Series) -> dict:
    """Top-5 share, top-10 share and Gini of a country-level variable.

    Parameters
    ----------
    values : pd.Series
        Non-negative values, one per country.

    Returns
    -------
    dict
        Keys "top5", "top10", "gini".
    """
    return {"top5": top_share(values, 5), "top10": top_share(values, 10), "gini": gini(values)}


def zero_stats(zero_share: pd.Series) -> dict:
    """Distribution of the share of zero flows across countries.

    Parameters
    ----------
    zero_share : pd.Series
        Share of zero flows, one per country.

    Returns
    -------
    dict
        Keys "zero_p10", "zero_median", "zero_p90", "n_no_zero".
    """
    return {
        "zero_p10": zero_share.quantile(0.10),
        "zero_median": zero_share.median(),
        "zero_p90": zero_share.quantile(0.90),
        "n_no_zero": (zero_share == 0).sum(),  # countries trading with all 200 partners
    }

def size_fit(agg: pd.DataFrame) -> pd.DataFrame:
    """Fit ln trade on ln GDP across countries and keep the residual.

    Parameters
    ----------
    agg : pd.DataFrame
        Country aggregates with "value" (trade) and "gdp", both in thousands USD.

    Returns
    -------
    pd.DataFrame
        agg with ln_gdp, ln_trade and resid (ln trade minus its fitted value).
    """
    return (agg
        .assign(ln_gdp=lambda d: np.log(d["gdp"]),
                ln_trade=lambda d: np.log(d["value"]))
        .assign(resid=lambda d: smf.ols("ln_trade ~ ln_gdp", data=d).fit().resid)
    )

def residualise(pos: pd.DataFrame, y: str, controls: list, with_fe: bool = False):
    """
    Residuals of the OLS of a column of `pos` on a constant, controls and optionally exporter and importer fixed effects.

    Parameters
    ----------
    pos : pd.DataFrame
        DataFrame with the dependent variable, the controls and optionally the exporter and importer dummies.
    y : str
        Column of `pos` used as dependent variable.
    controls : list of str
        Columns of `pos` used as regressors.
    with_fe : bool, default False
        Whether to add the exporter and importer dummies `fe`.

    Returns
    -------
    pd.Series
        OLS residuals, indexed like `pos`.
    """
    # Exporter and importer dummies (one of each dropped)
    fe = pd.get_dummies(pos[["iso3_o", "iso3_d"]], drop_first=True, dtype=float)
    X = pd.concat([pos[controls], fe], axis=1) if with_fe else pos[controls]
    return sm.OLS(pos[y], sm.add_constant(X)).fit().resid