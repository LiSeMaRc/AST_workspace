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


def make_optimizer(net: nn.Module, lr: float, weight_decay: float, lr_linear: float | None = None) -> optim.Adam:
    """Adam with weight decay on every parameter except embeddings and the linear part of skip networks.

    lr_linear : learning rate of the linear part of a skip network (default: lr). Adam moves every
        weight by about its learning rate at each step whatever the size of the gradient, so a smaller
        rate keeps the PPML part from being shaken by the mini-batch noise.
    """
    named = list(net.named_parameters())
    penalised = [p for n, p in named if not n.startswith(UNPENALISED_PREFIX)]
    emb = [p for n, p in named if n.startswith("emb_")]
    linear = [p for n, p in named if n.startswith("linear.")]
    groups = [{"params": penalised}]
    if emb:
        groups.append({"params": emb, "weight_decay": 0.0})
    if linear:
        groups.append({"params": linear, "weight_decay": 0.0, **({"lr": lr_linear} if lr_linear is not None else {})})
    return optim.Adam(groups, lr=lr, weight_decay=weight_decay)


def clip_gradients(net: nn.Module, max_norm: float) -> None:
    """Gradient clipping (total norm of the gradients at most max_norm).

    Skip networks: the MLP and the linear part are clipped separately. Otherwise the gradient of the
    linear part (large with many dummies or a strong anchor) would shrink the MLP's update, and the
    MLP would not be trained as in the hybrid network.
    """
    if hasattr(net, "linear") and hasattr(net, "mlp"):
        nn.utils.clip_grad_norm_(net.mlp.parameters(), max_norm)
        nn.utils.clip_grad_norm_(net.linear.parameters(), max_norm)
    else:
        nn.utils.clip_grad_norm_(net.parameters(), max_norm)


def run_epoch(net: nn.Module, head: Head, optimizer: optim.Optimizer, X: torch.Tensor, y: torch.Tensor,
              offset: torch.Tensor | float, settings: TrainSettings, anchor: float = 0.0) -> None:
    """One pass over the rows in random mini-batches, reshuffled at every epoch.

    anchor > 0 (skip networks): adds anchor/2 * ||W - W_0||^2 to each mini-batch loss, which pulls the
    linear part back towards its starting point (gradient anchor * (W - W_0), as Adam's weight decay).
    """
    net.train()
    perm = torch.randperm(len(y))
    for i in range(0, len(y), settings.batch_size):
        idx = perm[i:i + settings.batch_size]
        optimizer.zero_grad()
        off = offset[idx] if torch.is_tensor(offset) else offset
        loss = head.loss(net(X[idx]) + off, y[idx])
        if anchor > 0:
            loss = loss + 0.5 * anchor * net.anchor_penalty()
        loss.backward()
        clip_gradients(net, settings.max_norm)
        optimizer.step()


def train_network(X: pd.DataFrame, y: pd.Series, variant: NetworkVariant, hp: dict, epochs: int, seed: int,
                  settings: TrainSettings = TrainSettings(), offset: np.ndarray | None = None,
                  X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None,
                  offset_val: np.ndarray | None = None,
                  linear_feats: list[str] | None = None) -> tuple[FittedNetwork, pd.DataFrame]:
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
    linear_feats : PPML features of the trained linear part (skip variants only), among the columns of X.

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
    extra = {}
    if variant.linear_start is not None:
        if not linear_feats:
            raise ValueError("A skip variant needs the features of its linear part (ppml_specs).")
        extra = variant.linear_part(X, y, linear_feats, encoder, head)
    starts_at_linear_model = offset is not None or "linear_weight" in extra
    net = variant.build(encoder.n_numeric, n_ids, hp,
                        head, head.initial_bias(y.values, has_offset=starts_at_linear_model), **extra)
    optimizer = make_optimizer(net, lr=hp.get("lr", 1e-2), weight_decay=hp["weight_decay"],
                               lr_linear=hp.get("lr_linear"))
    fit = FittedNetwork(net, encoder, head)

    curve = []
    for epoch in range(epochs):
        run_epoch(net, head, optimizer, X_t, y_t, off_t, settings, anchor=hp.get("anchor", 0.0))
        if settings.record_curve:
            row = {"epoch": epoch + 1, "train_dev": mean_poisson_deviance(y, fit.predict(X, offset))}
            if X_val is not None:
                row["val_dev"] = mean_poisson_deviance(y_val, fit.predict(X_val, offset_val))
            curve.append(row)
    return fit, pd.DataFrame(curve)
