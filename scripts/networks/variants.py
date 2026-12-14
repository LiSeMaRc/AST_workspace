"""Named network variants: which architecture, which output head, which starting point.

A variant is everything that distinguishes "Network (hybrid)" from "Network (two-part)", etc.,
apart from the tuned hyperparameters. Adding a model to the comparison = adding one entry to VARIANTS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.models import ppml_log_pred
from scripts.networks.architectures import ARCHITECTURES
from scripts.networks.heads import Head, PoissonHead, TwoPartHead

HYPERPARAMETERS = {"depth", "width", "weight_decay", "lr", "lambda2", "emb_dim"}


def two_part_log_pred(X_fit: pd.DataFrame, y_fit: pd.Series, X_new: list[pd.DataFrame],
                      feats: list[str]) -> list[np.ndarray]:
    """Fit the two-part PPML (logit + PPML on positive flows); return both linear predictors on X_new.

    Returns, for each data set of X_new, an (n, 2) array: log-odds of trading, ln of the positive-flow PPML.
    """
    logit = Pipeline([("scale", StandardScaler()),
                      ("logit", LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=1000))]
                     ).fit(X_fit[feats], y_fit > 0)
    pos = (y_fit > 0).values
    m_pos = ppml_log_pred(X_fit[pos], y_fit[pos], X_new, feats)
    return [np.column_stack([logit.decision_function(X[feats]), m]) for X, m in zip(X_new, m_pos)]


@dataclass(frozen=True)
class NetworkVariant:
    """Structure of a network model, independent of its tuned hyperparameters.

    Attributes
    ----------
    architecture : str
        Key of ARCHITECTURES ("mlp", "embedding", ...).
    two_part : bool
        Two output heads (participation x positive flow) instead of one Poisson index.
    ppml_start : bool
        Hybrid: the (two-part) PPML linear predictor, fitted on the same training rows, is a fixed
        offset added to the output, so training starts exactly at PPML and learns a correction.
    id_cols : tuple[str, ...]
        Integer country-id columns passed unscaled to the architecture (embeddings).
    """
    architecture: str = "mlp"
    two_part: bool = False
    ppml_start: bool = False
    id_cols: tuple[str, ...] = ()

    def head(self, hp: dict) -> Head:
        return TwoPartHead(hp.get("lambda2", 1.0)) if self.two_part else PoissonHead()

    def build(self, p: int, n_ids: int, hp: dict, head: Head, out_bias: list[float] | None):
        unknown = set(hp) - HYPERPARAMETERS
        if unknown:
            raise ValueError(f"Unknown hyperparameters: {sorted(unknown)}")
        return ARCHITECTURES[self.architecture](p, n_ids, hp, head.n_out, out_bias)

    def offsets(self, X_fit: pd.DataFrame, y_fit: pd.Series, X_new: list[pd.DataFrame],
                ppml_feats: list[str] | None) -> list[np.ndarray | None]:
        """Log-scale starting point on each data set of X_new (Nones if not a hybrid variant)."""
        if not self.ppml_start:
            return [None] * len(X_new)
        if not ppml_feats:
            raise ValueError("A hybrid variant needs the PPML features of its starting point (ppml_specs).")
        fn = two_part_log_pred if self.two_part else ppml_log_pred
        return fn(X_fit, y_fit, X_new, ppml_feats)


VARIANTS: dict[str, NetworkVariant] = {
    "Network": NetworkVariant(),
    "Network (hybrid)": NetworkVariant(ppml_start=True),
    "Network (two-part)": NetworkVariant(two_part=True),
    "Network (two-part hybrid)": NetworkVariant(two_part=True, ppml_start=True),
    "Network (embeddings)": NetworkVariant(architecture="embedding", id_cols=("id_o", "id_d")),
}
