"""Comparison across methods: PPML baseline, and the best model of every method class studied before.

The methods were studied in this order: interpretable -> ensemble -> boosting -> neural network (METHOD_ORDER).
Each notebook compares its variants with
- PPML, the baseline (same test pairs, seed by seed), and
- "Best <class>" for every earlier class: in each design, the variant of that class with the largest
  deviance gain over PPML, averaged over the 5 robustness splits (per-split gaps, then the mean).
  A different variant can lead in different designs; reference_table() says which one.

Every notebook saves its test metrics in long format: index (model, design) for the main split,
(seed, model, design) for the 5 robustness splits. This module reads them (MAIN_FILES, ROBUSTNESS_FILES).

Typical use, in the boosting notebook:
    combined = with_references(metrics_boost, "Boosting")                    # + PPML, Best interpretable, Best ensemble
    plot_vs_references(combined)                                             # gain over PPML, references in grey
    gaps_to_references(combined, "Boosting")                                 # gain over each "Best <class>"
    rob = with_references(metrics_rob, "Boosting", robustness=True)          # same across the 5 splits
    plot_vs_references(rob, robustness=True)
    reference_table("Boosting")                                              # which variant leads where

Conclusion (all classes): leaders_table(), plot_leaders(), plot_gain_heatmap(load_metrics(robustness=True)).

A design run by a single class (CLASS_DESIGNS: A + FE + unil., boosting only) appears only in that class's
comparisons (with_references, reference_table with method="Boosting"). Everywhere else, including the
conclusion, it is left out; load_metrics(for_method="Boosting") keeps it.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from scripts.config import COLORWAY, OUTPUT_DIR, SEED
from scripts.evaluation import compare_to_baseline, plot_gaps
from scripts.robustness import (GAIN_SCALE, GAP_FORMATS, GAP_METRICS, format_gap_summary, gap_summary, gaps_by_split,
                                plot_gap_summary)

METHOD_ORDER = ["Interpretable", "Ensemble", "Boosting", "Neural network"]
BASELINE = "PPML"

# Method class -> saved files of the main split: (path under OUTPUT_DIR, model name for files without a model column)
MAIN_FILES: dict[str, list[tuple[str, str | None]]] = {
    "Interpretable": [("meth1_poisson_regression/ppml_models_metrics_seed{seed}.csv", None)],
    "Ensemble": [("meth2_random_forest/rf_metrics_{seed}.csv", "Random forest"),
                 ("meth2_random_forest/rf_synth_metrics_{seed}.csv", "RF + synthetic features"),
                 ("meth2_random_forest/rf_2part_metrics_{seed}.csv", None)],
    "Boosting": [("meth3_poisson_boosting/boost_metrics_seed{seed}.csv", None)],
    "Neural network": [("meth4_neural_networks/nn_metrics_seed{seed}.csv", None)],
}
# Method class -> saved robustness files across splits (index seed, model, design)
ROBUSTNESS_FILES: dict[str, list[str]] = {
    "Interpretable": ["meth1_poisson_regression/ppml_models_metrics_robustness_seeds.csv"],
    "Ensemble": ["meth2_random_forest/rf_metrics_robustness_seeds.csv"],
    "Boosting": ["meth3_poisson_boosting/boost_metrics_robustness.csv"],
    "Neural network": ["meth4_neural_networks/nn_metrics_robustness_seeds.csv"],
}
DESIGN_ORDER = ["A", "A + FE", "A + FE + unil.", "B", "C"]
# Designs run by a single class -> that class. They are shown only in its own comparisons (for_method).
CLASS_DESIGNS = {"A + FE + unil.": "Boosting"}
REFERENCE_GREYS = ["#4d4d4d", "#8c8c8c", "#bdbdbd", "#d9d9d9"]  # "Best <class>" bars, in METHOD_ORDER
# The notebook's own models: the project colours without its grey, plus two shades of the sequential palette
OWN_COLOURS = [c for c in COLORWAY if c != "#8c8c8c"] + ["#b0506f", "#4a1a4f", "#ecbfca"]


def reference_name(method: str) -> str:
    """Model name of the reference series of a class, e.g. "Best boosting"."""
    return f"Best {method.lower()}"


def hidden_designs(for_method: str | None) -> list[str]:
    """Designs left out of the comparisons drawn for `for_method`: those run only by another class."""
    return [d for d, owner in CLASS_DESIGNS.items() if owner != for_method]


def previous_methods(method: str | None) -> list[str]:
    """Classes studied before `method` (all classes if None)."""
    return METHOD_ORDER if method is None else METHOD_ORDER[:METHOD_ORDER.index(method)]


# ===========================================================
# Loading
# ===========================================================
def _read(path: Path, model: str | None, index: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if model is not None:  # files saved with the design as their only index
        df = df.rename(columns={df.columns[0]: "design"}).assign(model=model)
    return df.set_index(index)


def load_metrics(robustness: bool = False, seed: int = SEED, output_dir: Path = OUTPUT_DIR,
                 methods: list[str] | None = None, verbose: bool = True,
                 for_method: str | None = None) -> pd.DataFrame:
    """Saved test metrics of every class, index (method, model, design), or (seed, method, model, design).

    A model reported by several files (PPML is refitted as the baseline in several notebooks) is kept
    once. PPML is always attributed to the first class (interpretable models).
    for_method: class whose comparisons the metrics are for. Designs run only by another class
    (CLASS_DESIGNS) are left out; None (the conclusion) leaves out every such design.
    """
    index = ["seed", "model", "design"] if robustness else ["model", "design"]
    frames = []
    for method in methods or METHOD_ORDER:
        entries = ([(f, None) for f in ROBUSTNESS_FILES[method]] if robustness
                   else [(f.format(seed=seed), name) for f, name in MAIN_FILES[method]])
        for rel, model in entries:
            path = Path(output_dir) / rel
            if not path.exists():
                if verbose:
                    print(f"missing, skipped: {rel}")
                continue
            frames.append(_read(path, model, index).assign(method=method))
    out = pd.concat(frames)
    out = out[~out.index.duplicated(keep="first")]
    out.loc[out.index.get_level_values("model") == BASELINE, "method"] = METHOD_ORDER[0]
    out = out[~out.index.get_level_values("design").isin(hidden_designs(for_method))]
    out = out.set_index("method", append=True)
    return out.reorder_levels((["seed"] if robustness else []) + ["method", "model", "design"])


def model_methods(metrics: pd.DataFrame) -> pd.Series:
    """Model name -> method class."""
    idx = metrics.index.to_frame(index=False)[["model", "method"]].drop_duplicates("model")
    return idx.set_index("model")["method"]


def _designs(values) -> list[str]:
    present = list(dict.fromkeys(values))
    return [d for d in DESIGN_ORDER if d in present] + [d for d in present if d not in DESIGN_ORDER]


# ===========================================================
# Leaders and references
# ===========================================================
def class_leaders(robust: pd.DataFrame | None = None, methods: list[str] | None = None,
                  metric: str = "poisson_dev", baseline: str = BASELINE) -> pd.DataFrame:
    """Leading variant of each class in each design, on the 5 robustness splits.

    The gap with PPML is computed split by split (same test pairs), then averaged: the leader has the
    largest mean gain. PPML itself is a candidate of the interpretable class (gain 0).

    Returns index (method, design), columns model, mean, std, wins (splits where better than PPML), n.
    """
    robust = load_metrics(robustness=True, verbose=False) if robust is None else robust
    gaps = gaps_by_split(robust.droplevel("method"), baseline)[metric]
    stats = (gaps.groupby(level=["model", "design"]).agg(["mean", "std", "count"])
             .join((gaps > 0).groupby(level=["model", "design"]).sum().rename("wins"))
             .rename(columns={"count": "n"}).reset_index())
    base = (robust.xs(baseline, level="model").index.to_frame(index=False)[["design"]].drop_duplicates()
            .assign(model=baseline, mean=0.0, std=0.0, n=np.nan, wins=np.nan))
    stats = pd.concat([stats, base], ignore_index=True)
    stats["method"] = stats["model"].map(model_methods(robust))
    stats = stats[stats["method"].isin(methods or METHOD_ORDER)]
    best = stats.loc[stats.groupby(["method", "design"])["mean"].idxmax()]
    best = best.assign(method=pd.Categorical(best["method"], METHOD_ORDER, ordered=True),
                       design=pd.Categorical(best["design"], _designs(best["design"]), ordered=True))
    return best.sort_values(["method", "design"]).set_index(["method", "design"])[["model", "mean", "std", "wins", "n"]]


def reference_table(method: str | None = None, robust: pd.DataFrame | None = None) -> pd.DataFrame:
    """Which variant is "Best <class>" in each design, for the classes before `method` (all if None)."""
    robust = load_metrics(robustness=True, verbose=False, for_method=method) if robust is None else robust
    leaders = class_leaders(robust, previous_methods(method))
    return (leaders["model"].unstack("design")
            .rename(index=reference_name).rename_axis(index="reference", columns="design"))


def best_so_far(method: str | None, robustness: bool = False, metrics: pd.DataFrame | None = None,
                robust: pd.DataFrame | None = None, include_baseline: bool = True) -> pd.DataFrame:
    """Metrics of PPML and of the "Best <class>" series of every class before `method` (all if None).

    "Best <class>" takes, in each design, the rows of that class's leader (class_leaders).
    Index (model, design), or (seed, model, design) if robustness. No method level.
    """
    robust = load_metrics(robustness=True, verbose=False, for_method=method) if robust is None else robust
    metrics = (robust if robustness else load_metrics(verbose=False, for_method=method)) if metrics is None else metrics
    flat = metrics.droplevel("method")
    leaders = class_leaders(robust, previous_methods(method)).reset_index()
    parts = [flat.xs(BASELINE, level="model", drop_level=False)] if include_baseline else []
    for _, r in leaders.iterrows():
        mask = ((flat.index.get_level_values("model") == r["model"])
                & (flat.index.get_level_values("design") == r["design"]))
        rows = flat[mask].rename(index={r["model"]: reference_name(r["method"])}, level="model")
        parts.append(rows)
    return pd.concat(parts)


def with_references(own: pd.DataFrame, method: str, robustness: bool = False) -> pd.DataFrame:
    """A notebook's metrics with PPML and the "Best <class>" series of every earlier class added.

    own : index (model, design), or (seed, model, design) for robustness, as computed in the notebook.
        Its own PPML rows, if any, are kept (identical to the saved ones: same splits).
    Returns the same index, references first, ready for plot_vs_references and gaps_to_references.
    """
    refs = best_so_far(method, robustness)
    if "method" in own.index.names:
        own = own.droplevel("method")
    refs = refs[~refs.index.isin(own.index)]
    out = pd.concat([refs, own])
    order = {m: i for i, m in enumerate(dict.fromkeys(out.index.get_level_values("model")))}
    return out.sort_index(level="model", key=lambda s: s.map(order), sort_remaining=False)


def own_models(combined: pd.DataFrame) -> list[str]:
    """Models of a combined table that are neither the baseline nor a "Best <class>" reference."""
    refs = {reference_name(m) for m in METHOD_ORDER} | {BASELINE}
    return [m for m in dict.fromkeys(combined.index.get_level_values("model")) if m not in refs]


def gaps_to_references(combined: pd.DataFrame, method: str, cols: list[str] | None = None,
                       robustness: bool | None = None) -> pd.DataFrame:
    """Gain of the notebook's models over each "Best <class>" of the earlier classes (positive = better).

    Both models are first compared with PPML on the same test pairs; the gap to the reference is the
    difference of the two gains. For the deviance this is in points of PPML's deviance (0.10 = the model
    removes 10% more of PPML's deviance than the reference), which stays stable when the reference has
    a very low deviance on one split; for the other metrics it is the plain difference.
    Main split: one number per (reference, model, design). Robustness: 'mean (sd) [splits better/n]'.
    """
    cols = cols or list(GAP_METRICS)
    robustness = ("seed" in combined.index.names) if robustness is None else robustness
    gaps = gaps_by_split(combined, BASELINE)[cols]
    mine = gaps[gaps.index.get_level_values("model").isin(own_models(combined))]
    out = {}
    for ref in map(reference_name, previous_methods(method)):
        if ref not in gaps.index.get_level_values("model"):
            continue
        ref_gap = gaps.xs(ref, level="model").reindex(mine.index.droplevel("model"))
        diff = (mine - ref_gap.to_numpy()).dropna(how="all")
        if diff.empty:
            continue
        if robustness:
            grouped = diff.groupby(level=["model", "design"], sort=False)
            summary = pd.concat({"mean": grouped.mean(), "std": grouped.std(),
                                 "wins": (diff > 0).groupby(level=["model", "design"], sort=False).sum(),
                                 "n": grouped.count()}, axis=1).swaplevel(axis=1)[cols]
            diff = format_gap_summary(summary)
        out[ref] = diff
    return pd.concat(out, names=["reference"]) if out else pd.DataFrame()


# ===========================================================
# Figures (project template from scripts.config)
# ===========================================================
def _recolor(fig: go.Figure) -> go.Figure:
    """References in greys (darkest = earliest class), the notebook's own models in the project colours."""
    greys = {reference_name(m): g for m, g in zip(METHOD_ORDER, REFERENCE_GREYS)}
    own = [n for n in dict.fromkeys(tr.name for tr in fig.data) if n not in greys]
    colours = {**greys, **{n: OWN_COLOURS[i % len(OWN_COLOURS)] for i, n in enumerate(own)}}
    fig.for_each_trace(lambda tr: tr.update(marker_color=colours.get(tr.name, tr.marker.color)))
    return fig


def plot_vs_references(combined: pd.DataFrame, robustness: bool | None = None, title: str | None = None,
                       metric_titles: dict[str, str] | None = None) -> go.Figure:
    """Gain over PPML of the notebook's models and of the "Best <class>" references (grey bars).

    Main split: evaluation.plot_gaps (bars, rank of each model). Robustness: robustness.plot_gap_summary
    (mean ± 1 sd across splits, splits where better than PPML).
    """
    robustness = ("seed" in combined.index.names) if robustness is None else robustness
    if robustness:
        fig = plot_gap_summary(combined, metric_titles=metric_titles,
                               title=title or "Gain over PPML across 5 splits, with the best model of each "
                                              "earlier class (grey): mean ± 1 sd, splits where better")
    else:
        fig = plot_gaps(combined, metric_titles=metric_titles,
                        title=title or "Gain over PPML, with the best model of each earlier class in grey "
                                       "(positive = better)")
    fig.update_layout(width=1200)
    return _recolor(fig)


def leaders_table(robust: pd.DataFrame | None = None, methods: list[str] | None = None) -> pd.DataFrame:
    """Leading variant of each class in each design, with its deviance gain over PPML: 'mean (sd) [wins/n]'."""
    lead = class_leaders(robust, methods).reset_index()
    fmt = GAP_FORMATS["poisson_dev"]
    lead["gain over PPML"] = [("baseline" if r.model == BASELINE else
                               f"{r['mean']:{fmt}} ({r['std']:{fmt}}) [{r['wins']:.0f}/{r['n']:.0f}]")
                              for _, r in lead.iterrows()]
    return lead.set_index(["design", "method"]).sort_index()[["model", "gain over PPML"]]


def plot_leaders(robustness: bool = True, title: str | None = None) -> go.Figure:
    """Best variant of every class in each design, gain over PPML (one colour per class).

    robustness=True: mean ± 1 sd across the 5 splits; False: main split, same leaders.
    """
    refs = best_so_far(None, robustness)
    if robustness:
        fig = plot_gap_summary(refs, title=title or "Best variant of each class: gain over PPML across 5 splits "
                                                    "(mean ± 1 sd, splits where better)")
    else:
        fig = plot_gaps(refs, title=title or "Best variant of each class: gain over PPML on the main split")
    colours = {reference_name(m): COLORWAY[i] for i, m in enumerate(METHOD_ORDER)}
    fig.for_each_trace(lambda tr: tr.update(marker_color=colours.get(tr.name, tr.marker.color)))
    fig.update_layout(width=1200)
    return fig


def plot_gain_heatmap(metrics: pd.DataFrame, metric: str = "poisson_dev", baseline: str = BASELINE,
                      title: str | None = None, show_sd: bool = True, bold_best: bool = True) -> go.Figure:
    """Every model x design: gain over the baseline on one metric (main split, or mean of per-split gaps).

    Rows grouped by class, columns = designs; teal = better than the baseline, burgundy = worse,
    light grey = same. Blank = not run in that design. Across splits, each cell reads "mean (sd)" if
    show_sd; the colour is set by the mean only. bold_best: the largest gain of each design is in bold.
    """
    methods = model_methods(metrics)
    flat = metrics.droplevel("method")
    gaps = gaps_by_split(flat, baseline)[metric]
    sd = None
    if "seed" in gaps.index.names:
        by_cell = gaps.groupby(level=["model", "design"], sort=False)
        gaps, sd = by_cell.mean(), by_cell.std()
    mat = gaps.unstack("design").dropna(axis=1, how="all")
    mat = mat[_designs(mat.columns)]
    rows = sorted([(methods[m], m) for m in mat.index],
                  key=lambda r: (METHOD_ORDER.index(r[0]), list(mat.index).index(r[1])))
    mat = mat.loc[[m for _, m in rows]]
    if sd is not None:  # same rows and columns as the means
        sd = sd.unstack("design").reindex(index=mat.index, columns=mat.columns)
    mat.index = [f"{meth} · {m}" for meth, m in rows]

    fmt = GAP_FORMATS.get(metric, ".3f")
    text = None
    if (sd is not None and show_sd) or bold_best:
        # Cell labels: "mean (sd)" across splits, the value alone otherwise; blank where the model was not run
        sds = sd.to_numpy() if sd is not None and show_sd else np.full(mat.shape, np.nan)
        text = [["" if pd.isna(v) else f"{v:{fmt}}" + ("" if pd.isna(s) else f" ({s:{fmt}})")
                 for v, s in zip(row_mean, row_sd)]
                for row_mean, row_sd in zip(mat.to_numpy(), sds)]
        if bold_best:  # largest gain of each design (column), positive = better for every metric
            for j, col in enumerate(mat.columns):
                if mat[col].notna().any():
                    i = mat.index.get_loc(mat[col].idxmax())
                    text[i][j] = f"<b>{text[i][j]}</b>"
    bound = np.nanmax(np.abs(mat.to_numpy()))
    fig = px.imshow(mat, text_auto=fmt if text is None else False, aspect="auto", color_continuous_scale=GAIN_SCALE,
                    range_color=[-bound, bound],
                    title=title or f"{GAP_METRICS.get(metric, metric)}: gain over {baseline} (positive = better)",
                    labels={"x": "", "y": "", "color": ""})
    if text is not None:
        fig.update_traces(text=text, texttemplate="%{text}")
    fig.update_xaxes(side="top")
    fig.update_yaxes(automargin=True)
    sizes = pd.Series([meth for meth, _ in rows]).value_counts(sort=False)
    for y in sizes.cumsum().iloc[:-1] - 0.5:  # white separators between classes
        fig.add_hline(y=y, line_color="white", line_width=4, line_dash="solid")
    fig.update_coloraxes(colorbar_tickformat=fmt)
    fig.update_layout(height=max(400, 26 * len(mat) + 150), width=1000, margin=dict(t=110))
    return fig
