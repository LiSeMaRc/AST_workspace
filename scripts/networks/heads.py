"""Output heads: what the network's output neurons mean, how they are trained and turned into flows.

A head bundles the three things that differ between the one-part and the two-part networks:
the number of output neurons, the training loss, and the inverse link that maps the output
indices back to expected flows (and probabilities of trading).
"""
from __future__ import annotations

from typing import Protocol

import numpy as np
import torch
import torch.nn as nn


class Head(Protocol):
    n_out: int
    scaled_outputs: np.ndarray  # 1 for outputs on the log-flow scale, 0 for log-odds

    def initial_bias(self, y: np.ndarray, has_offset: bool) -> list[float] | None: ...
    def loss(self, index: torch.Tensor, y: torch.Tensor) -> torch.Tensor: ...
    def to_flows(self, index: np.ndarray, target_scale: float) -> tuple[np.ndarray, np.ndarray | None]: ...


class PoissonHead:
    """One output: a = ln E[X/s | x]. Trained with the Poisson loss mean(exp(a) - y a)."""
    n_out = 1
    scaled_outputs = np.array([1.0])

    def __init__(self):
        self._poisson = nn.PoissonNLLLoss(log_input=True, full=False)

    def initial_bias(self, y: np.ndarray, has_offset: bool) -> list[float] | None:
        # 0 = ln(mean of y / s): every row starts at the mean flow (or exactly at PPML with an offset)
        return None

    def loss(self, index: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self._poisson(index[:, 0], y)

    def to_flows(self, index: np.ndarray, target_scale: float) -> tuple[np.ndarray, None]:
        return target_scale * np.exp(index[:, 0]), None


class TwoPartHead:
    """Two outputs: f1 = log-odds of trading, f2 = ln E[X/s | X > 0, x]. E[X] = sigmoid(f1) * s * exp(f2).

    Loss: logistic loss on all rows + lambda2 * Poisson loss on the positive rows.
    """
    n_out = 2
    scaled_outputs = np.array([0.0, 1.0])

    def __init__(self, lambda2: float = 1.0):
        self.lambda2 = lambda2
        self._poisson = nn.PoissonNLLLoss(log_input=True, full=False)
        self._bce = nn.BCEWithLogitsLoss()

    def initial_bias(self, y: np.ndarray, has_offset: bool) -> list[float] | None:
        if has_offset:
            return None  # starts exactly at the two-part PPML
        d = (y > 0).mean()  # P(trade) = d and E[X/s | X > 0] = 1/d
        return [np.log(d / (1 - d)), -np.log(d)]

    def loss(self, index: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        pos = y > 0
        return self._bce(index[:, 0], pos.float()) + self.lambda2 * self._poisson(index[pos, 1], y[pos])

    def to_flows(self, index: np.ndarray, target_scale: float) -> tuple[np.ndarray, np.ndarray]:
        p = 1 / (1 + np.exp(-index[:, 0]))
        return p * target_scale * np.exp(index[:, 1]), p
