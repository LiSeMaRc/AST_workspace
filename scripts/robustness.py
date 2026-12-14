"""Robustness checks shared by all methods: refit with fixed hyperparameters on alternative data, summarise, plot.

A robustness check asks whether the conclusions of the main split survive choices that were made
somewhat arbitrarily. Three sources of variation are covered by the same runner:
- train/test split: splits = {seed: make_splits(..., seed=seed)}, level="seed";
- period: splits = {"2019": split, "2017-2019": split_avg}, level="period" (fit seed fixed with fit_seeds);
- initialisation (networks): splits = {s: split for s in init_seeds}, level="init_seed".

Every method plugs in through a *predictor*: a function (split, seed) -> {spec name: test predictions}.
For example, for boosting:
    lambda split, seed: fit_pred_boost_fixed(split, SPECS, HPS["gb"], nu=NU, seed=seed)

Typical use:
    metrics = run_robustness(splits, SPECS, {"PPML": ppml_predictor(PPML_SPECS), **my_predictors},
                             cache_file=OUTPUT_DIR / OUT / "metrics_robustness_seeds.csv")
    robustness_table(metrics)               # mean (sd) of the scale-free metrics
    gap_summary(metrics)                    # gain over PPML: mean, sd, number of splits where better
    plot_gap_summary(metrics)               # the same as a figure
    plot_gap_heatmap(metrics, "poisson_dev")  # split by split
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, Hashable

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from scripts.config import DIV
from scripts.evaluation import compare_to_baseline, evaluate
from scripts.models import fit_pred_ppml

Split = dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
Specs = dict[str, tuple[str, list[str]]]
Predictor = Callable[[Split, int], dict[str, np.ndarray]]

# Metrics comparable across splits (level metrics depend on the size of the test flows)
SCALE_FREE = ["D2", "rmsle", "spearman", "auc_trade"]
# Gaps reported against the baseline: relative for the deviance, absolute for the others
GAP_METRICS = {"poisson_dev": "Poisson deviance (relative gap)", "rmsle": "RMSLE",
               "spearman": "Spearman", "auc_trade": "AUC"}
GAP_FORMATS = {"poisson_dev": ".0%", "D2": ".3f", "rmsle": ".2f", "spearman": ".3f", "auc_trade": ".3f"}
# Gain heatmaps: the project's diverging palette reversed, so better than the baseline (positive) is teal
# and worse (negative) is burgundy. config.DIV itself stays teal -> burgundy for the correlation maps.
GAIN_SCALE = DIV[::-1]


# ===========================================================
# Running
# ===========================================================
def ppml_predictor(ppml_specs: Specs) -> Predictor:
    """Predictor of unpenalised PPML, the common baseline. ppml_specs: spec name -> (design, PPML features)."""
    def predict(split: Split, seed: int) -> dict[str, np.ndarray]:
        return fit_pred_ppml(split, ppml_specs)[1]
    return predict


def ppml_specs_like(specs: Specs, ppml_feats: dict[str, list[str]]) -> Specs:
    """(design, PPML features) for each spec name of `specs`: the PPML baseline on the same test sets."""
    return {n: (d, ppml_feats[n]) for n, (d, _) in specs.items()}


def _load_cache(cache_file: Path | None, level: str) -> pd.DataFrame:
    if cache_file is not None and Path(cache_file).exists():
        return pd.read_csv(cache_file, index_col=[level, "model", "design"])
    return pd.DataFrame()


def run_robustness(splits: dict[Hashable, Split], specs: Specs, predictors: dict[str, Predictor],
                   level: str = "seed", fit_seeds: dict[Hashable, int] | None = None,
                   cache_file: Path | None = None, rerun: bool = False) -> pd.DataFrame:
    """Refit every model on every split and evaluate it on that split's test sets.

    Parameters
    ----------
    splits : key -> split (design -> (X_train, X_test, y_train, y_test)). Keys label the rows (e.g. seeds).
    specs : spec name -> (design, features); only the design is used here, to find each test set.
    predictors : model name -> function (split, seed) -> {spec name: test predictions}.
        A predictor may return only some specs (e.g. embeddings on "A + FE" only).
    level : name of the index level holding the split keys ("seed", "period", "init_seed").
    fit_seeds : key -> seed passed to the predictor; default: the key itself (must then be an int).
    cache_file : CSV updated after every (key, model). Already computed pairs are reloaded, not refitted,
        so a long run can be interrupted and resumed. Delete the file (or rerun=True) to start over.

    Returns
    -------
    metrics : index (level, model, design), one column per metric of `evaluate`.
    """
    done = pd.DataFrame() if rerun else _load_cache(cache_file, level)
    done_pairs = {(str(k), m) for k, m in zip(done.index.get_level_values(level).astype(str),
                                             done.index.get_level_values("model"))} if len(done) else set()
    rows, t0 = [done] if len(done) else [], time.time()
    for key, split in splits.items():
        seed = fit_seeds[key] if fit_seeds is not None else key
        for model, predict in predictors.items():
            if (str(key), model) in done_pairs:
                continue
            preds = predict(split, seed)
            block = pd.DataFrame({n: evaluate(split[specs[n][0]][3], p) for n, p in preds.items()}).T
            block.index = pd.MultiIndex.from_tuples([(key, model, n) for n in block.index],
                                                    names=[level, "model", "design"])
            rows.append(block)
            if cache_file is not None:
                Path(cache_file).parent.mkdir(parents=True, exist_ok=True)
                pd.concat(rows).to_csv(cache_file)
            print(f"{level} {key}, {model}: done ({(time.time() - t0) / 60:.1f} min)")
    metrics = pd.concat(rows)
    if cache_file is not None:  # reloaded keys come back as strings from the CSV for non-int levels
        metrics = pd.read_csv(cache_file, index_col=[level, "model", "design"])
    return metrics.sort_index(level=[level], sort_remaining=False)


# ===========================================================
# Summaries
# ===========================================================
def robustness_table(metrics: pd.DataFrame, cols: list[str] = SCALE_FREE, level: str = "seed",
                     digits: int = 3) -> pd.DataFrame:
    """Mean (standard deviation) of each metric across the splits, by model and design, as strings."""
    return (metrics[cols]
            .groupby(level=["model", "design"], sort=False)
            .agg(lambda s: f"{s.mean():.{digits}f} ({s.std():.{digits}f})"))


def gaps_by_split(metrics: pd.DataFrame, baseline: str = "PPML") -> pd.DataFrame:
    """Gap with the baseline on each split (positive = better), from compare_to_baseline."""
    return compare_to_baseline(metrics, baseline=baseline)


def gap_summary(metrics: pd.DataFrame, baseline: str = "PPML", cols: list[str] | None = None,
                level: str = "seed") -> pd.DataFrame:
    """Gain over the baseline across splits: mean, sd and number of splits where the model is better.

    Returns columns (metric, stat) with stat in mean, std, wins, n; index (model, design).
    """
    cols = cols or list(GAP_METRICS)
    gaps = gaps_by_split(metrics, baseline)[cols]
    grouped = gaps.groupby(level=["model", "design"], sort=False)
    return pd.concat({"mean": grouped.mean(), "std": grouped.std(),
                      "wins": (gaps > 0).groupby(level=["model", "design"], sort=False).sum(),
                      "n": grouped.count()}, axis=1).swaplevel(axis=1)[cols]


def format_gap_summary(summary: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """'mean (sd) [wins/n]' strings, e.g. '12% (6%) [5/5]', for tables in the report."""
    cols = cols or list(dict.fromkeys(summary.columns.get_level_values(0)))
    out = {}
    for c in cols:
        fmt = GAP_FORMATS.get(c, ".3f")
        s = summary[c]
        out[c] = [f"{m:{fmt}} ({sd:{fmt}}) [{w:.0f}/{n:.0f}]"
                  for m, sd, w, n in zip(s["mean"], s["std"], s["wins"], s["n"])]
    return pd.DataFrame(out, index=summary.index)


# ===========================================================
# Figures (project template from scripts.config)
# ===========================================================
def plot_gap_summary(metrics: pd.DataFrame, baseline: str = "PPML", metric_titles: dict[str, str] | None = None,
                     models: list[str] | None = None, title: str | None = None, level: str = "seed") -> go.Figure:
    """Gain over the baseline across splits: bar = mean, error bar = 1 sd, label = splits where better.

    One facet per metric, x = design, colour = model. Positive = better than the baseline.
    Same layout as evaluation.plot_gaps (single split), so the two figures read the same way.
    """
    metric_titles = metric_titles or GAP_METRICS
    gaps = gaps_by_split(metrics, baseline)[list(metric_titles)]
    if models is not None:
        gaps = gaps[gaps.index.get_level_values("model").isin(models)]
    long = (gaps.reset_index()
            .melt(id_vars=[level, "model", "design"], var_name="metric", value_name="gap")
            .dropna(subset=["gap"]))
    stats = (long.groupby(["model", "design", "metric"], sort=False)["gap"]
             .agg(mean="mean", std="std", wins=lambda g: (g > 0).sum(), n="count")
             .reset_index()
             .assign(label=lambda d: d["wins"].astype(str) + "/" + d["n"].astype(str)))
    order = {"metric": list(metric_titles), "model": list(dict.fromkeys(long["model"])),
             "design": list(dict.fromkeys(long["design"]))}

    fig = px.bar(stats, x="design", y="mean", error_y="std", color="model", barmode="group", text="label",
                 facet_col="metric", facet_col_wrap=2, facet_row_spacing=0.15, facet_col_spacing=0.08,
                 category_orders=order,
                 title=title or f"Gain over {baseline} across splits: mean ± 1 sd, splits where better",
                 labels={"design": "", "mean": "", "model": ""})
    fig.update_traces(textposition="inside", insidetextanchor="start", textfont_size=10)
    fig.update_yaxes(matches=None, showticklabels=True)
    format_percent_facet(fig, "poisson_dev")
    fig.add_hline(y=0, row="all", col="all")
    fig.for_each_annotation(lambda a: a.update(text=metric_titles.get(a.text.split("=")[-1], a.text)))
    fig.update_layout(height=750, bargap=0.3, bargroupgap=0.1)
    return fig


def format_percent_facet(fig: go.Figure, metric: str = "poisson_dev") -> None:
    """Show the y axis of one facet (e.g. the relative deviance gap) in percent."""
    for tr in fig.data:
        if f"metric={metric}" in (tr.hovertemplate or ""):
            axis = "yaxis" + (tr.yaxis[1:] if tr.yaxis != "y" else "")
            fig.layout[axis].tickformat = ".0%"


def plot_gap_heatmap(metrics: pd.DataFrame, metric: str = "poisson_dev", baseline: str = "PPML",
                     models: list[str] | None = None, title: str | None = None, level: str = "seed") -> go.Figure:
    """Split-by-split gap with the baseline for one metric. Rows: design · model, columns: splits.

    Diverging scale centred on 0: teal = better than the baseline, burgundy = worse, light grey = same.
    """
    gaps = gaps_by_split(metrics, baseline)[metric]
    if models is not None:
        gaps = gaps[gaps.index.get_level_values("model").isin(models)]
    mat = gaps.unstack(level).reorder_levels(["design", "model"])
    designs = list(dict.fromkeys(mat.index.get_level_values("design")))
    mat = mat.sort_index(level="design", key=lambda s: s.map(designs.index), sort_remaining=False)
    mat.index = [f"{d} · {m}" for d, m in mat.index]
    bound = np.nanmax(np.abs(mat.to_numpy()))
    fmt = GAP_FORMATS.get(metric, ".3f")
    fig = px.imshow(mat, text_auto=fmt, aspect="auto", color_continuous_scale=GAIN_SCALE, range_color=[-bound, bound],
                    title=title or f"{GAP_METRICS.get(metric, metric)}: gap with {baseline} (positive = better)",
                    labels={"x": "", "y": "", "color": ""})
    fig.update_xaxes(type="category", side="top", tickprefix=f"{level.replace('_', ' ')} ")
    fig.update_yaxes(automargin=True)
    sizes = pd.Series([r.split(" · ")[0] for r in mat.index]).value_counts(sort=False).reindex(designs)
    for y in sizes.cumsum().iloc[:-1] - 0.5:  # white separators between designs
        fig.add_hline(y=y, line_color="white", line_width=4, line_dash="solid")
    fig.update_coloraxes(colorbar_tickformat=fmt)
    fig.update_layout(height=max(350, 28 * len(mat) + 150), margin=dict(t=110))
    return fig
