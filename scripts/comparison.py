"""Comparison across methods: load every notebook's saved metrics, pick the leaders, plot them the same way.

Each method notebook saves its test metrics in long format (index model, design) for the main split,
and (seed, model, design) for the robustness splits. This module gathers them, tags each model with
its method family, and draws the comparison figures with the project template (scripts.config).

Typical use (conclusion notebook):
    metrics = load_metrics()                      # main split, index (method, model, design)
    rob = load_metrics(robustness=True)           # index (seed, method, model, design)
    leaders = leading_models(metrics)             # best variant of each method, per design
    plot_gain_heatmap(metrics)                    # every model x design, gain over PPML
    plot_leaders(metrics)                         # best variant of each method vs PPML
    plot_leaders(rob, robustness=True)            # same, mean ± sd across the 5 splits

To add a method or a results file: add an entry to MAIN_FILES / ROBUSTNESS_FILES.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from scripts.config import DIV, OUTPUT_DIR, SEED
from scripts.evaluation import HIGHER_IS_BETTER, compare_to_baseline
from scripts.robustness import GAP_FORMATS, GAP_METRICS, format_percent_facet

# Method family -> saved files of the main split: (path under OUTPUT_DIR, model name for files without a model column)
MAIN_FILES: dict[str, list[tuple[str, str | None]]] = {
    "Poisson GLM": [("meth1_poisson_regression/ppml_models_metrics_seed{seed}.csv", None)],
    "Random forest": [("meth2_random_forest/rf_metrics_{seed}.csv", "Random forest"),
                      ("meth2_random_forest/rf_synth_metrics_{seed}.csv", "RF + synthetic features"),
                      ("meth2_random_forest/rf_2part_metrics_{seed}.csv", None)],
    "Boosting": [("meth3_poisson_boosting/boost_metrics_seed{seed}.csv", None)],
    "Neural network": [("meth4_neural_networks/nn_metrics_seed{seed}.csv", None)],
}
# Method family -> saved robustness files across splits (index seed, model, design)
ROBUSTNESS_FILES: dict[str, list[str]] = {
    "Poisson GLM": ["meth1_poisson_regression/ppml_models_metrics_robustness_seeds.csv"],
    "Random forest": ["meth2_random_forest/rf_metrics_robustness_seeds.csv"],
    "Boosting": ["meth3_poisson_boosting/boost_metrics_robustness.csv"],
    "Neural network": ["meth4_neural_networks/nn_metrics_robustness_seeds.csv"],
}
DESIGN_ORDER = ["A", "A + FE", "A + FE + unil.", "B", "C"]
BASELINE = "PPML"


# ===========================================================
# Loading
# ===========================================================
def _read(path: Path, model: str | None, index: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if model is not None:  # files saved with the design as their only index
        df = df.rename(columns={df.columns[0]: "design"}).assign(model=model)
    return df.set_index(index)


def load_metrics(robustness: bool = False, seed: int = SEED, output_dir: Path = OUTPUT_DIR,
                 verbose: bool = True) -> pd.DataFrame:
    """Saved test metrics of every method, index (method, model, design), or (seed, method, model, design).

    A model reported by several files (e.g. PPML, re-run as the baseline of the boosting robustness)
    is kept once, from the first method that reports it. Missing files are skipped with a message.
    """
    index = ["seed", "model", "design"] if robustness else ["model", "design"]
    frames = []
    if robustness:
        entries = [(m, f, None) for m, files in ROBUSTNESS_FILES.items() for f in files]
    else:
        entries = [(m, f.format(seed=seed), name) for m, files in MAIN_FILES.items() for f, name in files]
    for method, rel, model in entries:
        path = Path(output_dir) / rel
        if not path.exists():
            if verbose:
                print(f"missing, skipped: {rel}")
            continue
        frames.append(_read(path, model, index).assign(method=method))
    out = pd.concat(frames)
    out = out[~out.index.duplicated(keep="first")]
    out = out.set_index("method", append=True)
    order = (["seed"] if robustness else []) + ["method", "model", "design"]
    return out.reorder_levels(order)


def drop_method(metrics: pd.DataFrame) -> pd.DataFrame:
    """Remove the method level (for functions of evaluation.py that expect (model, design))."""
    return metrics.droplevel("method")


def model_methods(metrics: pd.DataFrame) -> pd.Series:
    """Model name -> method family."""
    idx = metrics.index.to_frame(index=False)[["model", "method"]].drop_duplicates()
    return idx.set_index("model")["method"]


# ===========================================================
# Leaders
# ===========================================================
def leading_models(metrics: pd.DataFrame, metric: str = "poisson_dev", per_method: bool = True) -> pd.DataFrame:
    """Best model of each method (or overall) in each design, on one metric of the main split.

    For robustness metrics, pass metrics averaged over seeds (see mean_over_splits).
    Returns one row per (design, method) with the leading model and its value.
    """
    sign = 1 if metric in HIGHER_IS_BETTER else -1
    df = metrics[metric].reset_index()
    df = df[df["model"] != BASELINE] if per_method else df
    keys = ["design", "method"] if per_method else ["design"]
    best = df.loc[(df[metric] * sign).groupby([df[k] for k in keys]).idxmax()]
    return (best.assign(design=pd.Categorical(best["design"], _designs(best["design"]), ordered=True))
            .sort_values(keys).set_index(keys)[["model", metric]])


def mean_over_splits(metrics: pd.DataFrame, level: str = "seed") -> pd.DataFrame:
    """Average of each metric across splits, index (method, model, design)."""
    return metrics.groupby(level=["method", "model", "design"], sort=False).mean()


def _designs(values) -> list[str]:
    present = list(dict.fromkeys(values))
    return [d for d in DESIGN_ORDER if d in present] + [d for d in present if d not in DESIGN_ORDER]


# ===========================================================
# Figures
# ===========================================================
def plot_gain_heatmap(metrics: pd.DataFrame, metric: str = "poisson_dev", baseline: str = BASELINE,
                      title: str | None = None) -> go.Figure:
    """Every model x design: gain over the baseline on one metric (main split, or mean over splits).

    Rows grouped by method, columns = designs; white = same as the baseline. Blank = not run in that design.
    """
    if "seed" in metrics.index.names:
        metrics = mean_over_splits(metrics)
    gaps = compare_to_baseline(drop_method(metrics), baseline=baseline)[metric]
    methods = model_methods(metrics)
    mat = gaps.unstack("design").dropna(axis=1, how="all")  # designs without a baseline row
    mat = mat[_designs(mat.columns)]
    rows = [(methods[m], m) for m in mat.index]
    method_order = list(dict.fromkeys(metrics.index.get_level_values("method")))
    rows = sorted(rows, key=lambda r: (method_order.index(r[0]), list(mat.index).index(r[1])))
    mat = mat.loc[[m for _, m in rows]]
    mat.index = [f"{meth} · {m}" for meth, m in rows]

    fmt = GAP_FORMATS.get(metric, ".3f")
    bound = np.nanmax(np.abs(mat.to_numpy()))
    fig = px.imshow(mat, text_auto=fmt, aspect="auto", color_continuous_scale=DIV, range_color=[-bound, bound],
                    title=title or f"{GAP_METRICS.get(metric, metric)}: gain over {baseline} (positive = better)",
                    labels={"x": "", "y": "", "color": ""})
    fig.update_xaxes(side="top")
    fig.update_yaxes(automargin=True)
    sizes = pd.Series([meth for meth, _ in rows]).value_counts(sort=False)
    for y in sizes.cumsum().iloc[:-1] - 0.5:  # white separators between methods
        fig.add_hline(y=y, line_color="white", line_width=4, line_dash="solid")
    fig.update_coloraxes(colorbar_tickformat=fmt)
    fig.update_layout(height=max(400, 26 * len(mat) + 150), width=1000, margin=dict(t=110))
    return fig


def plot_leaders(metrics: pd.DataFrame, metric_titles: dict[str, str] | None = None, select_on: str = "poisson_dev",
                 baseline: str = BASELINE, title: str | None = None) -> go.Figure:
    """Best variant of each method in each design (selected on `select_on`), gain over the baseline.

    Main split: one bar per (design, method); the leading model is in the hover and in leaders_table.
    Robustness metrics (index with "seed"): leaders chosen on the mean over splits; bar = mean gain,
    error bar = 1 sd across splits. Colour = method family (at most 5 colours in the template).
    """
    metric_titles = metric_titles or GAP_METRICS
    robust = "seed" in metrics.index.names
    means = mean_over_splits(metrics) if robust else metrics
    leaders = leading_models(means, select_on).reset_index()
    leaders["design"] = leaders["design"].astype(str)
    keep = set(zip(leaders["model"], leaders["design"]))

    gaps = compare_to_baseline(drop_method(metrics), baseline=baseline)[list(metric_titles)]
    sel = [(m, d) in keep for m, d in zip(gaps.index.get_level_values("model"), gaps.index.get_level_values("design"))]
    long = (gaps[sel].reset_index()
            .melt(id_vars=[c for c in gaps.index.names], var_name="metric", value_name="gap")
            .merge(leaders[["design", "method", "model"]], on=["model", "design"]))
    stats = (long.groupby(["method", "model", "design", "metric"], sort=False)["gap"]
             .agg(mean="mean", std="std").reset_index())
    order = {"metric": list(metric_titles), "design": _designs(stats["design"]),
             "method": list(dict.fromkeys(metrics.index.get_level_values("method")))}

    stats = stats.dropna(subset=["mean"])  # designs without a baseline row
    order["design"] = _designs(stats["design"])
    fig = px.bar(stats, x="design", y="mean", error_y="std" if robust else None, color="method",
                 hover_data=["model"], barmode="group", facet_col="metric", facet_col_wrap=2, facet_row_spacing=0.15,
                 facet_col_spacing=0.08, category_orders=order,
                 title=title or (f"Best variant of each method: gain over {baseline}"
                                 + (" across splits, mean ± 1 sd" if robust else "") + " (positive = better)"),
                 labels={"design": "", "mean": "", "method": ""})
    fig.update_yaxes(matches=None, showticklabels=True)
    format_percent_facet(fig, "poisson_dev")
    fig.add_hline(y=0, row="all", col="all")
    fig.for_each_annotation(lambda a: a.update(text=metric_titles.get(a.text.split("=")[-1], a.text)))
    fig.update_layout(height=800, bargap=0.25, bargroupgap=0.05)
    return fig


def leaders_table(metrics: pd.DataFrame, cols: list[str] | None = None, select_on: str = "poisson_dev",
                  baseline: str = BASELINE) -> pd.DataFrame:
    """Table of the best variant of each method per design, with its gain over the baseline.

    Robustness metrics: 'mean (sd)' across splits. Ready for save_latex_table.
    """
    cols = cols or list(GAP_METRICS)
    robust = "seed" in metrics.index.names
    means = mean_over_splits(metrics) if robust else metrics
    leaders = leading_models(means, select_on).reset_index()
    leaders["design"] = leaders["design"].astype(str)
    gaps = compare_to_baseline(drop_method(metrics), baseline=baseline)[cols]
    grouped = gaps.groupby(level=["model", "design"])
    mean, std = grouped.mean(), grouped.std()
    rows = {}
    for _, r in leaders.iterrows():
        key = (r["model"], r["design"])
        rows[(r["design"], r["method"], r["model"])] = {
            c: (f"{mean.loc[key, c]:{GAP_FORMATS.get(c, '.3f')}}"
                + (f" ({std.loc[key, c]:{GAP_FORMATS.get(c, '.3f')}})" if robust else ""))
            for c in cols}
    out = pd.DataFrame(rows).T
    out.index.names = ["design", "method", "model"]
    return out[~out.apply(lambda r: r.str.startswith("nan")).all(axis=1)]  # designs without a baseline row
