import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.metrics import (mean_poisson_deviance, d2_tweedie_score, mean_squared_error, mean_absolute_error, roc_auc_score, log_loss, brier_score_loss, accuracy_score)

def evaluate(y: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute out-of-sample metrics for predicted trade flows.

    Parameters
    ----------
    y : pd.Series
        Observed flows.
    y_pred : np.ndarray
        Predicted flows (strictly positive).

    Returns
    -------
    metrics : dict[str, float]
        Poisson deviance, D2, RMSE, MAE, RMSLE, Spearman correlation, and, if the
        test set contains zeros, AUC for trade > 0 and share of predicted trade on zeros.
    """
    metrics = {
        "poisson_dev": mean_poisson_deviance(y, y_pred),
        "D2": d2_tweedie_score(y, y_pred, power=1),
        "rmse": np.sqrt(mean_squared_error(y, y_pred)),
        "mae": mean_absolute_error(y, y_pred),
        "rmsle": np.sqrt(mean_squared_error(np.log1p(y), np.log1p(y_pred))),
        "spearman": pd.Series(y.values).corr(pd.Series(y_pred), method="spearman"),
    }
    # Zero-related checks only make sense when the test set contains zeros
    if (y == 0).any():
        metrics["auc_trade"] = roc_auc_score(y > 0, y_pred)
        metrics["share_pred_on_zeros"] = y_pred[y.values == 0].sum() / y_pred.sum()
    return metrics


def evaluate_participation(y, p):
    """Compute out-of-sample metrics for the predicted probability of trading.

    Parameters
    ----------
    y : pd.Series
        Observed flows (converted to 1 if positive, 0 otherwise).
    p : np.ndarray
        Predicted probabilities of a positive flow.

    Returns
    -------
    metrics : dict[str, float]
        AUC, log-loss, Brier score, accuracy at 0.5, share of positive flows.
    """
    d = (y > 0).astype(int)
    return {
        "auc": roc_auc_score(d, p),
        "log_loss": log_loss(d, p),
        "brier": brier_score_loss(d, p),
        "accuracy": accuracy_score(d, p >= 0.5),
        "share_positive": d.mean(),  # accuracy of always predicting "trade"
    }

#===========================================================
# Comparison with a baseline model
#===========================================================
def evaluate_specs(
    split: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    preds: dict[str, dict[str, np.ndarray]]
    ) -> pd.DataFrame:
    """Out-of-sample metrics of several models, each predicted on the test set of every spec.

    Parameters
    ----------
    split : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), for one seed.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    preds : dict[str, dict[str, np.ndarray]]
        Model name -> spec name -> predicted flows on the test set of that spec.

    Returns
    -------
    metrics : pd.DataFrame
        Index (model, design), one column per metric of `evaluate`; ready for compare_to_baseline.
    """
    return pd.concat(
        {m: pd.DataFrame({n: evaluate(split[d][3], p[n]) for n, (d, _) in specs.items()}).T
         for m, p in preds.items()},
        names=["model", "design"]
    )

# Direction of each metric returned by `evaluate`
HIGHER_IS_BETTER = ["D2", "spearman", "auc_trade"]
LOWER_IS_BETTER = ["poisson_dev", "rmse", "mae", "rmsle", "share_pred_on_zeros"]
# Metrics in the units of trade: only comparable within a design, so compared in relative terms
LEVEL_METRICS = ["poisson_dev", "rmse", "mae"]


def compare_to_baseline(metrics: pd.DataFrame, baseline: str = "PPML") -> pd.DataFrame:
    """Gap of each model with a baseline model, computed within each design (and seed, if any).

    Parameters
    ----------
    metrics : pd.DataFrame
        One row per model and design, one column per metric (as returned by `evaluate`).
        The index must have a "model" level; its other levels (e.g. "design", or "seed"
        and "design") identify the test set. Example: index (model, design), as in the
        saved file ppml_models_metrics_seed42.csv.
    baseline : str, default "PPML"
        Value of the "model" level used as the reference.

    Returns
    -------
    gaps : pd.DataFrame
        Same index and columns as `metrics`, without the baseline rows. Positive values
        mean better than the baseline:
        - level metrics (poisson_dev, rmse, mae): relative gap, e.g. 0.25 = 25% lower;
        - other metrics: absolute gap, e.g. 0.04 = D2 higher by 0.04.
        NaN where the baseline has no row for that test set, or for unknown metrics.

    Notes
    -----
    Comparisons are always made on the same test set: a model in design B is compared with
    the baseline in design B, never with another design.
    """
    if baseline not in metrics.index.get_level_values("model"):
        raise ValueError(f"Baseline {baseline!r} not found in the 'model' level of the index.")

    # Baseline row of each test set, repeated for every model evaluated on that test set
    others = metrics.drop(index=baseline, level="model")
    base = metrics.xs(baseline, level="model").reindex(others.index.droplevel("model"))
    base.index = others.index

    # +1 if higher is better, -1 if lower is better (NaN for unknown metrics)
    sign = pd.Series({c: 1.0 if c in HIGHER_IS_BETTER else -1.0 if c in LOWER_IS_BETTER else np.nan
                      for c in metrics.columns})

    # Difference with the baseline: relative for level metrics, absolute otherwise
    gaps = others - base
    level_cols = [c for c in LEVEL_METRICS if c in gaps.columns]
    gaps[level_cols] = gaps[level_cols] / base[level_cols]
    return gaps * sign





# Default metrics of the comparison figure: relative deviance gap and scale-free metrics
METRIC_TITLES = {"poisson_dev": "Poisson deviance (relative gap)", "rmse": "RMSE","rmsle": "RMSLE",
                 "spearman": "Spearman", "auc_trade": "AUC"}


def plot_gaps(
    metrics: pd.DataFrame,
    baseline: str = "PPML",
    metric_titles: dict[str, str] | None = None,
    title: str | None = None
    ) -> go.Figure:
    """Bar chart of the gap of each model with a baseline, by design and metric, with the rank of each model.

    Parameters
    ----------
    metrics : pd.DataFrame
        Index (model, design), one column per metric, baseline rows included (as for compare_to_baseline).
    baseline : str, default "PPML"
        Value of the "model" level used as the reference.
    metric_titles : dict[str, str], optional
        Metric -> facet title, in display order; METRIC_TITLES if None.
    title : str, optional
        Figure title; "Gain over <baseline> (positive = better)" if None.

    Returns
    -------
    fig : go.Figure
        One facet per metric, one bar per (design, model); "#k" = rank of the model within (design, metric),
        baseline excluded. Specs without a baseline row are dropped.
    """
    metric_titles = metric_titles or METRIC_TITLES

    # Gaps in long format, ranked within each test set and metric
    gaps = (
        compare_to_baseline(metrics, baseline=baseline)[list(metric_titles)]
        .dropna(how="all")  # specs without a baseline counterpart
        .reset_index()
        .melt(id_vars=["model", "design"], var_name="metric", value_name="gap")
        .assign(rank=lambda d: d.groupby(["design", "metric"])["gap"].rank(ascending=False, method="min")
                                .map("#{:.0f}".format),
                metric=lambda d: d["metric"].map(metric_titles))
    )

    fig = px.bar(gaps, x="design", y="gap", color="model", barmode="group", text="rank",
                 facet_col="metric", facet_col_wrap=2, facet_row_spacing=0.15, facet_col_spacing=0.08,
                 category_orders={"metric": list(metric_titles.values())},
                 title=title or f"Gain over {baseline} (positive = better)",
                 labels={"design": "", "gap": "", "model": ""})
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(matches=None, showticklabels=True)  # one scale per metric
    fig.add_hline(y=0, row="all", col="all")
    fig.for_each_annotation(lambda a: a.update(text=a.text.split("=")[-1]))  # "metric=AUC" -> "AUC"
    fig.update_layout(height=750, bargap=0.3, bargroupgap=0.1)
    return fig