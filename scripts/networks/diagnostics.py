"""Inspection of fitted networks: size, dead neurons, learning curves, country embeddings."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import torch
import torch.nn as nn

from scripts.networks.architectures import EmbeddingNetwork
from scripts.networks.training import FittedNetwork


def network_summary(fits: dict[str, FittedNetwork], X: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Layer sizes, number of parameters and share of dead hidden neurons of each fitted network.

    X : spec name -> training features. A neuron is dead if its ReLU output is 0 on every training row.
    """
    rows = {}
    for name, fit in fits.items():
        linears = [m for m in fit.net.modules() if isinstance(m, nn.Linear)]
        sizes = [linears[0].in_features] + [m.out_features for m in linears]

        alive = []
        hooks = [m.register_forward_hook(lambda _m, _inp, out: alive.append((out > 0).any(dim=0)))
                 for m in fit.net.modules() if isinstance(m, nn.ReLU)]
        fit.net.eval()
        with torch.no_grad():
            fit.net(fit.encoder.features(X[name]))
        for h in hooks:
            h.remove()

        rows[name] = {"layers": " -> ".join(map(str, sizes)),
                      "n_params": sum(p.numel() for p in fit.net.parameters()),
                      "dead_share": 1 - torch.cat(alive).float().mean().item() if alive else 0.0}
    return pd.DataFrame(rows).T


def plot_cv_curve(cv: pd.DataFrame, title: str) -> go.Figure:
    """Training and validation deviance against epochs for the selected candidate, averaged over folds."""
    best = cv.loc[cv["mean"].idxmin()]
    curve = (
        cv.query("cand == @best.cand")
        .melt(id_vars="epochs", value_vars=["train_mean", "mean"], var_name="set", value_name="deviance")
        .replace({"set": {"train_mean": "training", "mean": "validation"}})
    )
    fig = px.line(curve, x="epochs", y="deviance", color="set", log_y=True, title=title,
                  labels={"deviance": "Mean Poisson deviance (thousands of USD)", "epochs": "epoch", "set": ""})
    fig.add_vline(x=best["epochs"])  # early stopping: minimum of the validation curve
    return fig


def country_embeddings(fit: FittedNetwork, countries: np.ndarray) -> pd.DataFrame:
    """Exporter and importer vectors of a fitted embedding network: columns side, iso3, dim_0, ..., dim_{k-1}.

    countries : ISO3 codes sorted alphabetically, in the order of the ids.
    """
    if not isinstance(fit.net, EmbeddingNetwork):
        raise TypeError("country_embeddings needs a network of the 'embedding' architecture.")
    return (
        pd.concat({side: pd.DataFrame(emb.weight.detach().numpy(), index=countries[:emb.num_embeddings])
                         .add_prefix("dim_")
                   for side, emb in [("exporter", fit.net.emb_o), ("importer", fit.net.emb_d)]},
                  names=["side", "iso3"])
        .reset_index()
    )


def embedding_pca(emb: pd.DataFrame, n_components: int = 2) -> pd.DataFrame:
    """Principal components of the country vectors, side by side (exporter, importer).

    The raw dimensions are not identified: the first hidden layer can undo any invertible linear map of
    the vectors, so only their relative positions can be read, not their coordinates. PCA keeps the
    directions along which the countries differ most.
    Returns emb[["side", "iso3"]] with columns pc1, pc2, ... and the share of variance in `attrs`.
    """
    out = []
    for side, d in emb.groupby("side", sort=False):
        Z = d.filter(like="dim_").to_numpy()
        Z = Z - Z.mean(axis=0)
        u, s, vt = np.linalg.svd(Z, full_matrices=False)
        pcs = pd.DataFrame(u[:, :n_components] * s[:n_components],
                           columns=[f"pc{i + 1}" for i in range(n_components)], index=d.index)
        out.append(pd.concat([d[["side", "iso3"]], pcs], axis=1)
                   .assign(var_share=(s[:n_components] ** 2).sum() / (s ** 2).sum()))
    return pd.concat(out)


def orient_by_size(pca: pd.DataFrame, size: dict[str, pd.Series]) -> pd.Series:
    """Flip the sign of pc1 on each side so that it increases with the country's size (in place).

    The sign of a principal component is arbitrary. size : side -> trade or GDP by ISO3 code (levels).
    Returns the correlation of pc1 with log size on each side, after the flip.
    """
    r = {}
    for side, s in size.items():
        rows = pca["side"] == side
        corr = np.corrcoef(pca.loc[rows, "pc1"], np.log(s.reindex(pca.loc[rows, "iso3"])))[0, 1]
        if corr < 0:
            pca.loc[rows, "pc1"] *= -1
        r[side] = abs(corr)
    return pd.Series(r, name="corr_pc1_log_size")


def embedding_neighbours(emb: pd.DataFrame, side: str, countries: list[str], k: int = 5) -> pd.DataFrame:
    """The k nearest countries of each country in `countries`, in the full embedding space (Euclidean)."""
    d = emb[emb["side"] == side].set_index("iso3").filter(like="dim_")
    out = {}
    for c in countries:
        dist = ((d - d.loc[c]) ** 2).sum(axis=1).drop(c)
        out[c] = dist.nsmallest(k).index.tolist()
    return pd.DataFrame(out, index=[f"{i + 1}" for i in range(k)]).T.rename_axis("country")


def _place_labels(ax, xy: np.ndarray, texts: list, offset_pt: float = 3.0) -> None:
    """Greedy label placement, so that labels overlap neither each other nor the dots.

    Each label tries 8 positions around its point, at increasing distances; the position with the
    least overlap wins (overlaps with other labels weigh 10 times more than with dots). Labels moved
    away from their point get a thin leader line.
    """
    fig = ax.figure
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = fig.dpi / 72
    pts = ax.transData.transform(xy)
    dots = []
    for col in ax.collections:
        r = np.sqrt(col.get_sizes()[0]) / 2 * to_px  # marker radius in pixels
        dots += [np.array([x - r, y - r, x + r, y + r]) for x, y in ax.transData.transform(col.get_offsets())]
    dots = np.array(dots)
    directions = [(1, 1, "left", "bottom"), (-1, 1, "right", "bottom"), (1, -1, "left", "top"),
                  (-1, -1, "right", "top"), (1.4, 0, "left", "center"), (-1.4, 0, "right", "center"),
                  (0, 1.4, "center", "bottom"), (0, -1.4, "center", "top")]

    def overlap(box, others):
        if len(others) == 0:
            return 0.0
        o = np.asarray(others)
        w = np.clip(np.minimum(box[2], o[:, 2]) - np.maximum(box[0], o[:, 0]), 0, None)
        h = np.clip(np.minimum(box[3], o[:, 3]) - np.maximum(box[1], o[:, 1]), 0, None)
        return float((w * h).sum())

    placed = []
    for (x, y), t in zip(pts, texts):
        best = None
        for radius in (1, 2.5, 4.5):
            for dx, dy, ha, va in directions:
                pos = (x + dx * radius * offset_pt * to_px, y + dy * radius * offset_pt * to_px)
                t.set_position(ax.transData.inverted().transform(pos))
                t.set_ha(ha), t.set_va(va)
                bb = t.get_window_extent(renderer)
                box = np.array([bb.x0 - 1, bb.y0 - 1, bb.x1 + 1, bb.y1 + 1])
                cost = 10 * overlap(box, placed) + overlap(box, dots) + radius  # prefer close positions
                if best is None or cost < best[0]:
                    best = (cost, pos, ha, va, box, radius)
            if best[0] < 3:  # free position at this distance: stop
                break
        _, pos, ha, va, box, radius = best
        t.set_position(ax.transData.inverted().transform(pos))
        t.set_ha(ha), t.set_va(va)
        placed.append(box)
        if radius > 1:
            ax.annotate("", xy=ax.transData.inverted().transform((x, y)),
                        xytext=ax.transData.inverted().transform(((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)),
                        arrowprops=dict(arrowstyle="-", color="#9a9994", lw=0.5, shrinkA=6, shrinkB=3), zorder=1)


def plot_embedding_pca(pca: pd.DataFrame, side: str, groups: dict[str, list[str]],
                       references: list[str] = (), size_label: str = "country size") -> plt.Figure:
    """Static figure for the report: one side's country vectors on their first two principal components.

    pca : output of embedding_pca, with pc1 oriented by orient_by_size.
    groups : legend name -> ISO3 codes, highlighted in colour and labelled (at most 3 groups).
    references : ISO3 codes labelled in grey, for orientation (their dots are a darker grey).
    """
    if len(groups) > 3:
        raise ValueError("At most 3 highlighted groups: more colours cannot be told apart on a scatter plot.")
    colours = ["#257de0", "#f47230", "#00b894"]
    text, muted, context, line = "#191919", "#666666", "#c4c4c1", "#9a9994"
    d = pca[pca["side"] == side].set_index("iso3")
    shares = _component_shares(d)
    in_group = {c for cs in groups.values() for c in cs}

    with plt.rc_context({"font.size": 9, "axes.edgecolor": line, "axes.labelcolor": text,
                         "xtick.color": muted, "ytick.color": muted}):
        fig, ax = plt.subplots(figsize=(6.3, 3.9))
        rest = d.drop(index=[c for c in in_group | set(references) if c in d.index])
        ax.scatter(rest["pc1"], rest["pc2"], s=16, color=context, edgecolor="white", linewidth=0.6, zorder=2,
                   label="Other countries")
        ref = d.loc[list(references)]  # labelled for orientation: a darker grey, so the label finds its dot
        ax.scatter(ref["pc1"], ref["pc2"], s=16, color="#8c8c8c", edgecolor="white", linewidth=0.6, zorder=2)
        labelled, texts = [], []
        for (name, cs), col in zip(groups.items(), colours):
            g = d.loc[cs]
            ax.scatter(g["pc1"], g["pc2"], s=30, color=col, edgecolor="white", linewidth=0.8, zorder=3, label=name)
            for c in cs:
                labelled.append(d.loc[c, ["pc1", "pc2"]].to_numpy(float))
                texts.append(ax.text(0, 0, c, fontsize=8, color=text, zorder=4))
        for c in references:
            labelled.append(d.loc[c, ["pc1", "pc2"]].to_numpy(float))
            texts.append(ax.text(0, 0, c, fontsize=7.5, color=muted, zorder=4))

        x_label = f"PC1 ({shares[0]:.0%} of variance)" + (f": {size_label}  →" if size_label else "")
        ax.set_xlabel(x_label)
        ax.set_ylabel(f"PC2 ({shares[1]:.0%} of variance)")
        ax.grid(axis="y", color="#eeeeec", lw=0.8, zorder=0)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(loc="lower left", frameon=False, fontsize=8, handletextpad=0.3, borderaxespad=0.2)
        fig.tight_layout()
        _place_labels(ax, np.array(labelled), texts)
    return fig


def _component_shares(d: pd.DataFrame) -> np.ndarray:
    """Shares of variance of pc1, pc2 recovered from the scores (the scores are u * s, so their variances are s²/n)."""
    var = d.filter(regex=r"^pc\d+$").var(axis=0).to_numpy()
    total = d["var_share"].iloc[0]  # share of the total variance carried by the components kept
    return var / var.sum() * total


def linear_part_table(fit: FittedNetwork) -> pd.DataFrame:
    """Linear part of a skip network: starting (PPML) and trained coefficients, in the raw features' units.

    Columns: start, trained, change (trained - start), and rel_change (change / |start|).
    With a two-part head, one block per output ("participation", "positive flow").
    The coefficients are not gravity elasticities once trained: the MLP can also carry linear effects.
    """
    net = fit.net
    if not hasattr(net, "linear_idx"):
        raise TypeError("linear_part_table needs a network of the 'skip' architecture.")
    idx = net.linear_idx.numpy()
    feats = [fit.encoder.numeric_cols[i] for i in idx]
    sd = fit.encoder.scaler.scale_[idx]
    w0, w = net.linear_weight0.numpy(), net.linear.weight.detach().numpy()
    outputs = ["log flow"] if w.shape[0] == 1 else ["participation", "positive flow"]
    blocks = {}
    for k, out in enumerate(outputs):
        start, trained = w0[k] / sd, w[k] / sd
        blocks[out] = pd.DataFrame({"start": start, "trained": trained, "change": trained - start,
                                    "rel_change": (trained - start) / np.abs(start)}, index=feats)
    return pd.concat(blocks, names=["output", "feature"]) if len(blocks) > 1 else blocks[outputs[0]]
