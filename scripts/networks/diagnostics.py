"""Inspection of fitted networks: size, dead neurons, learning curves, country embeddings."""
from __future__ import annotations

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

    The raw dimensions are not identified (any rotation can be undone by the first layer), but
    distances between countries are: PCA keeps them as far as possible in 2 dimensions.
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
