"""Named network variants: which architecture, which output head, which starting point.

A variant is everything that distinguishes "Network (hybrid)" from "Network (two-part)", etc.,
apart from the tuned hyperparameters. Adding a model to the comparison = adding one entry to VARIANTS.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from scripts.models import ppml_log_pred
from scripts.networks.architectures import ARCHITECTURES
from scripts.networks.heads import Head, PoissonHead, TwoPartHead

HYPERPARAMETERS = {"depth", "width", "weight_decay", "lr", "lambda2", "emb_dim", "anchor", "lr_linear"}


def fit_ppml(X: pd.DataFrame, y: pd.Series, feats: list[str]) -> PoissonRegressor:
    """Unpenalised PPML, the same estimator as models.ppml_log_pred."""
    return PoissonRegressor(alpha=0, solver="newton-cholesky", max_iter=1000).fit(X[feats], y)


def fit_logit(X: pd.DataFrame, y: pd.Series, feats: list[str]) -> Pipeline:
    """Participation logit of the two-part PPML (standardised features, C = 1)."""
    return Pipeline([("scale", StandardScaler()),
                     ("logit", LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=1000))]
                    ).fit(X[feats], y > 0)


def two_part_log_pred(X_fit: pd.DataFrame, y_fit: pd.Series, X_new: list[pd.DataFrame],
                      feats: list[str]) -> list[np.ndarray]:
    """Fit the two-part PPML (logit + PPML on positive flows); return both linear predictors on X_new.

    Returns, for each data set of X_new, an (n, 2) array: log-odds of trading, ln of the positive-flow PPML.
    """
    logit = fit_logit(X_fit, y_fit, feats)
    pos = (y_fit > 0).values
    m_pos = ppml_log_pred(X_fit[pos], y_fit[pos], X_new, feats)
    return [np.column_stack([logit.decision_function(X[feats]), m]) for X, m in zip(X_new, m_pos)]


def linear_coefficients(X: pd.DataFrame, y: pd.Series, feats: list[str], two_part: bool) -> tuple[np.ndarray, np.ndarray]:
    """Coefficients (n_out, k) and intercepts (n_out,) of the (two-part) PPML on the raw features.

    One-part: PPML. Two-part: row 0 = participation logit (log-odds), row 1 = PPML on the positive flows.
    """
    if not two_part:
        m = fit_ppml(X, y, feats)
        return m.coef_[None, :], np.array([m.intercept_])
    logit = fit_logit(X, y, feats)
    sc, lg = logit.named_steps["scale"], logit.named_steps["logit"]
    coef_l = lg.coef_[0] / sc.scale_                              # back to the raw features
    int_l = lg.intercept_[0] - (lg.coef_[0] * sc.mean_ / sc.scale_).sum()
    pos = (y > 0).values
    m = fit_ppml(X[pos], y[pos], feats)
    return np.vstack([coef_l, m.coef_]), np.array([int_l, m.intercept_])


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
    linear_start : str or None
        Skip networks only (architecture "skip"): starting point of the trained linear part on the
        PPML features. "ppml": the (two-part) PPML estimates on the same training rows, so training
        starts exactly where the hybrid network starts; "zero": zero coefficients (wide & deep).
    """
    architecture: str = "mlp"
    two_part: bool = False
    ppml_start: bool = False
    id_cols: tuple[str, ...] = ()
    linear_start: str | None = None

    def __post_init__(self):
        if (self.architecture == "skip") != (self.linear_start is not None):
            raise ValueError("linear_start must be set for the 'skip' architecture, and only for it.")
        if self.linear_start not in (None, "ppml", "zero"):
            raise ValueError(f"Unknown linear_start: {self.linear_start}")
        if self.ppml_start and self.linear_start is not None:
            raise ValueError("A skip network trains its PPML part: it cannot also have a fixed PPML offset.")

    @property
    def needs_ppml_feats(self) -> bool:
        """The PPML features are needed: fixed offset (hybrid) or trained linear part (skip)."""
        return self.ppml_start or self.linear_start is not None

    def head(self, hp: dict) -> Head:
        return TwoPartHead(hp.get("lambda2", 1.0)) if self.two_part else PoissonHead()

    def build(self, p: int, n_ids: int, hp: dict, head: Head, out_bias: list[float] | None, **extra):
        unknown = set(hp) - HYPERPARAMETERS
        if unknown:
            raise ValueError(f"Unknown hyperparameters: {sorted(unknown)}")
        return ARCHITECTURES[self.architecture](p, n_ids, hp, head.n_out, out_bias, **extra)

    def linear_part(self, X: pd.DataFrame, y: pd.Series, linear_feats: list[str], encoder, head: Head) -> dict:
        """Inputs of the skip architecture: columns of the linear part and its starting values.

        The PPML coefficients are estimated on the raw features and converted to the network's units:
        standardised inputs z = (x - m) / sd and rescaled target X / s, so that
        W z + b = x'beta + c - ln s on the log-flow outputs (the log-odds output is not rescaled).
        """
        cols = encoder.numeric_cols
        missing = [f for f in linear_feats if f not in cols]
        if missing:
            raise ValueError(f"The PPML features must be among the network's inputs; missing: {missing[:5]}")
        idx = [cols.index(f) for f in linear_feats]
        if self.linear_start == "zero":
            return {"linear_idx": idx}
        coef, intercept = linear_coefficients(X, y, linear_feats, self.two_part)
        mean, sd = encoder.scaler.mean_[idx], encoder.scaler.scale_[idx]
        weight = coef * sd
        bias = intercept + coef @ mean - np.log(encoder.target_scale) * head.scaled_outputs
        return {"linear_idx": idx, "linear_weight": weight, "linear_bias": bias}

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
    # Learned skip connection: the PPML part is trained along with the network (starts at PPML)
    "Network (skip)": NetworkVariant(architecture="skip", linear_start="ppml"),
    "Network (two-part skip)": NetworkVariant(architecture="skip", two_part=True, linear_start="ppml"),
    # Same, linear part starting from zero (wide & deep); not tuned in the notebook
    "Network (wide & deep)": NetworkVariant(architecture="skip", linear_start="zero"),
}
