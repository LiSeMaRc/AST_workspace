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


#========================================================
# Model variables (preprocessing): written into the preprocessed CSVs
#========================================================

# Skewed positive variables, entered in logs (ln_<col>): elasticities in PPML
LOG_COLS = (["dist", "distcap", "distw_harmonic", "distw_arithmetic"]
            + [f"{v}_{s}" for v in ["gdp", "gdpcap", "entry_time", "entry_proc"] for s in ["o", "d"]])


def add_model_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Variables shared by every model, computed row by row (no parameter learned from the data).

    Adds:
    - ln_<col> for LOG_COLS;
    - bilateral versions of unilateral variables that matter through the pair:
      gmt_diff (time difference, hours), gatt_both, wto_both, eu_both (1 if both countries are members).

    Missing values stay missing: they are imputed later, with training medians, in each train/test split.
    """
    return (
        df.join(np.log(df[LOG_COLS]).add_prefix("ln_"))
        .assign(
            gmt_diff=lambda d: (d["gmt_offset_2020_o"] - d["gmt_offset_2020_d"]).abs(),
            gatt_both=lambda d: d["gatt_o"] * d["gatt_d"],
            wto_both=lambda d: d["wto_o"] * d["wto_d"],
            eu_both=lambda d: d["eu_o"] * d["eu_d"],
        )
    )


# Feature sets, chosen in the descriptive statistics (redundancy clusters)
# Parsimonious set: one variable per redundancy cluster (unregularised PPML)
BILATERAL = ["ln_dist", "gmt_diff", "comrelig", "diplo_disagreement",
             "contig", "comlang_off", "comleg_posttrans", "transition_legalchange",
             "col_dep_ever", "sibling_ever", "fta_wto", "wto_both", "eu_both"]
UNILATERAL = [f"{v}_{s}" for v in ["ln_gdp", "ln_gdpcap", "ln_entry_time"] for s in ["o", "d"]]
FEATURES = BILATERAL + UNILATERAL

# Full set: all features except exact identities (regularised models, trees, networks)
BILATERAL_FULL = BILATERAL + ["ln_distcap", "ln_distw_harmonic", "ln_distw_arithmetic",
                              "comlang_ethno", "col45", "col_dep", "comcol", "sibling",
                              "heg_o", "heg_d", "fta_wto_raw", "gatt_both"]
UNILATERAL_FULL = UNILATERAL + [f"{v}_{s}" for v in ["ln_entry_proc", "gatt"] for s in ["o", "d"]]
FEATURES_FULL = BILATERAL_FULL + UNILATERAL_FULL


#========================================================
# Country encodings (model side: each model uses its own)
#========================================================

CTY = ["iso3_o", "iso3_d"]  # country codes: categorical features in boosting
IDS = ["id_o", "id_d"]      # integer country ids: embeddings of the networks


def add_country_encodings(df: pd.DataFrame) -> pd.DataFrame:
    """Exporter and importer encodings used by the fixed-effect specifications (design A).

    Adds:
    - id_o, id_d: integer country codes (alphabetical order, same list for both sides) for embeddings;
    - fe_o_<iso3>, fe_d_<iso3>: exporter and importer dummies, one reference country per side.
    """
    countries = np.sort(df["iso3_o"].unique())
    out = df.assign(
        id_o=lambda d: pd.Categorical(d["iso3_o"], categories=countries).codes,
        id_d=lambda d: pd.Categorical(d["iso3_d"], categories=countries).codes,
    )
    return out.join(pd.get_dummies(out[CTY], prefix=["fe_o", "fe_d"], drop_first=True, dtype=int))


def fe_columns(df: pd.DataFrame) -> list[str]:
    """Exporter and importer dummies added by add_country_encodings."""
    return [c for c in df.columns if c.startswith(("fe_o_", "fe_d_"))]

def impute_median(df: pd.DataFrame, columns: List[str], medians: pd.Series | None = None) -> tuple[pd.DataFrame, pd.Series]:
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