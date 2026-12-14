"""Training one network by mini-batch Adam, and predicting with it."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import mean_poisson_deviance

from scripts.networks.architectures import UNPENALISED_PREFIX
from scripts.networks.heads import Head
from scripts.networks.inputs import InputEncoder
from scripts.networks.variants import NetworkVariant

PREDICTION_FLOOR = 1e-6  # the Poisson deviance needs strictly positive predictions (same floor as the forest)


@dataclass(frozen=True)
class TrainSettings:
    """Training settings that are fixed, not tuned.

    record_curve : compute the training (and validation) deviance after every epoch. Needed for the
        CV learning curves; switch it off to refit faster (it does not change the fitted network).
    """
    batch_size: int = 4096
    max_norm: float = 1.0  # gradient clipping threshold
    record_curve: bool = True


@dataclass
class FittedNetwork:
    """A trained network with the input scaling and output head needed to predict flows."""
    net: nn.Module
    encoder: InputEncoder
    head: Head

    def index(self, X: pd.DataFrame, offset: np.ndarray | None = None) -> np.ndarray:
        """Output indices (n, n_out) on the scale of the rescaled target, offset included."""
        off = self.encoder.offsets(offset, len(X), self.head.scaled_outputs)
        self.net.eval()
        with torch.no_grad():
            return (self.net(self.encoder.features(X)) + off).numpy().astype(np.float64)

    def predict(self, X: pd.DataFrame, offset: np.ndarray | None = None,
                return_prob: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray | None]:
        """Expected flows in thousands of USD (and probabilities of trading for a two-part head).

        The inverse links are applied in float64: in float32, exp underflows to 0 for very negative indices.
        """
        mu, p = self.head.to_flows(self.index(X, offset), self.encoder.target_scale)
        mu = np.clip(mu, PREDICTION_FLOOR, None)
        return (mu, p) if return_prob else mu


def make_optimizer(net: nn.Module, lr: float, weight_decay: float) -> optim.Adam:
    """Adam with weight decay on every parameter except embeddings (unpenalised, like PPML fixed effects)."""
    penalised = [p for n, p in net.named_parameters() if not n.startswith(UNPENALISED_PREFIX)]
    free = [p for n, p in net.named_parameters() if n.startswith(UNPENALISED_PREFIX)]
    groups = [{"params": penalised}] + ([{"params": free, "weight_decay": 0.0}] if free else [])
    return optim.Adam(groups, lr=lr, weight_decay=weight_decay)


def run_epoch(net: nn.Module, head: Head, optimizer: optim.Optimizer, X: torch.Tensor, y: torch.Tensor,
              offset: torch.Tensor | float, settings: TrainSettings) -> None:
    """One pass over the rows in random mini-batches, reshuffled at every epoch."""
    net.train()
    perm = torch.randperm(len(y))
    for i in range(0, len(y), settings.batch_size):
        idx = perm[i:i + settings.batch_size]
        optimizer.zero_grad()
        off = offset[idx] if torch.is_tensor(offset) else offset
        loss = head.loss(net(X[idx]) + off, y[idx])
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), settings.max_norm)
        optimizer.step()


def train_network(X: pd.DataFrame, y: pd.Series, variant: NetworkVariant, hp: dict, epochs: int, seed: int,
                  settings: TrainSettings = TrainSettings(), offset: np.ndarray | None = None,
                  X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None,
                  offset_val: np.ndarray | None = None) -> tuple[FittedNetwork, pd.DataFrame]:
    """Train one network of a given variant and hyperparameters.

    Parameters
    ----------
    X, y : training features (unscaled, with the id columns for embeddings) and flows (thousands of USD).
    variant : architecture, head and starting point.
    hp : hyperparameters (depth, width, weight_decay, lr, and lambda2 / emb_dim where relevant).
    epochs : number of passes over the training rows.
    seed : seeds the initialisation and the mini-batch shuffling.
    offset, offset_val : hybrid starting point on the training / validation rows (from variant.offsets).
    X_val, y_val : if given (and settings.record_curve), the validation deviance is recorded per epoch.

    Returns
    -------
    fit : FittedNetwork
    curve : one row per epoch with train_dev (and val_dev); empty if settings.record_curve is False.
    """
    torch.manual_seed(seed)  # initialisation and shuffling
    encoder = InputEncoder.fit(X, y, variant.id_cols)
    X_t, y_t = encoder.features(X), encoder.target(y)
    head = variant.head(hp)
    off_t = encoder.offsets(offset, len(y_t), head.scaled_outputs)
    if not torch.is_tensor(off_t):
        off_t = torch.zeros(len(y_t), head.n_out)

    n_ids = int(X[list(variant.id_cols)].max().max()) + 1 if variant.id_cols else 0
    net = variant.build(encoder.n_numeric, n_ids, hp,
                        head, head.initial_bias(y.values, has_offset=offset is not None))
    optimizer = make_optimizer(net, lr=hp.get("lr", 1e-2), weight_decay=hp["weight_decay"])
    fit = FittedNetwork(net, encoder, head)

    curve = []
    for epoch in range(epochs):
        run_epoch(net, head, optimizer, X_t, y_t, off_t, settings)
        if settings.record_curve:
            row = {"epoch": epoch + 1, "train_dev": mean_poisson_deviance(y, fit.predict(X, offset))}
            if X_val is not None:
                row["val_dev"] = mean_poisson_deviance(y_val, fit.predict(X_val, offset_val))
            curve.append(row)
    return fit, pd.DataFrame(curve)
