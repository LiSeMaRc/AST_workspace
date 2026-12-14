"""Network architectures: functions of the input tensor returning n_out output indices per row.

To add an architecture:
1. write a builder `my_builder(p, n_ids, hp, n_out, out_bias, **extra) -> nn.Module`
   (p: number of numeric features, n_ids: number of countries, hp: hyperparameters,
   extra: architecture-specific inputs, e.g. the linear part of the skip network);
2. register it in ARCHITECTURES;
3. add a NetworkVariant using it in scripts/networks/variants.py.
Its output weights should start at zero, so that training starts from the intercepts (or the offset).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn as nn


def build_mlp(p: int, depth: int, width: int, n_out: int = 1,
              out_bias: list[float] | None = None) -> nn.Sequential:
    """Feedforward ReLU network: `depth` hidden layers of `width` neurons, then n_out linear outputs.

    Hidden weights use He initialisation, biases start at zero. Output weights start at zero,
    so every row initially gets the output intercepts (`out_bias`, zeros if None).
    depth = 0 gives a linear index, i.e. PPML (or the two-part PPML) on standardised features.
    """
    sizes = [p] + [width] * depth  # (m_0, m_1, ..., m_L)
    layers = []
    for m_in, m_out in zip(sizes[:-1], sizes[1:]):
        layers += [nn.Linear(m_in, m_out), nn.ReLU()]
    layers.append(nn.Linear(sizes[-1], n_out))  # no activation: inverse links are applied by the head
    net = nn.Sequential(*layers)

    for layer in net[:-1:2]:  # hidden Linear layers
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)
    nn.init.zeros_(net[-1].weight)
    with torch.no_grad():
        net[-1].bias.copy_(torch.tensor(out_bias or [0.0] * n_out))
    return net


class EmbeddingNetwork(nn.Module):
    """MLP on the features plus a learned k-vector for the exporter and one for the importer.

    The input tensor holds the standardised features, then the exporter id and the importer id.
    Equivalent to feeding country dummies to the first layer with a rank-k constraint on their weights.
    """

    def __init__(self, p: int, n_ids: int, emb_dim: int, depth: int, width: int,
                 n_out: int = 1, out_bias: list[float] | None = None):
        super().__init__()
        self.emb_o = nn.Embedding(n_ids, emb_dim)
        self.emb_d = nn.Embedding(n_ids, emb_dim)
        for emb in (self.emb_o, self.emb_d):
            nn.init.normal_(emb.weight, std=0.1)  # small: the features dominate at the start
        self.mlp = build_mlp(p + 2 * emb_dim, depth, width, n_out, out_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ids = x[:, -2:].long()
        z0 = torch.cat([x[:, :-2], self.emb_o(ids[:, 0]), self.emb_d(ids[:, 1])], dim=1)
        return self.mlp(z0)


class SkipNetwork(nn.Module):
    """Learned skip connection: a linear index on the PPML features plus an MLP on all the features.

        a(x) = W z_lin + b + g(z),

    z: standardised features, z_lin: the PPML features among them (columns `linear_idx`).
    Unlike the hybrid network, where the PPML index is a fixed offset, W and b are trained together
    with g. They start at `linear_weight` / `linear_bias` (the PPML estimates, in the network's
    units, or zeros), and the MLP output weights start at zero, so training starts exactly at that
    linear model. The linear part is not penalised by the weight decay; `anchor_penalty` measures how
    far W has moved from its starting point (the training loss adds anchor/2 times it).
    """

    def __init__(self, p: int, linear_idx: list[int], depth: int, width: int, n_out: int = 1,
                 out_bias: list[float] | None = None, linear_weight: np.ndarray | None = None,
                 linear_bias: np.ndarray | None = None):
        super().__init__()
        # The MLP is built first, so that it gets exactly the random initialisation of the hybrid network
        # (same seed): with a frozen linear part, the skip network then reproduces the hybrid, and the
        # comparison of the two isolates the effect of training the linear part.
        self.mlp = build_mlp(p, depth, width, n_out, out_bias=None)  # output weights and bias at 0
        self.register_buffer("linear_idx", torch.tensor(linear_idx, dtype=torch.long))
        rng = torch.get_rng_state()  # the default initialisation of this layer is overwritten below: restore
        self.linear = nn.Linear(len(linear_idx), n_out)  # the generator so that the mini-batch order is the
        torch.set_rng_state(rng)                         # hybrid's too
        w0 = torch.zeros(n_out, len(linear_idx)) if linear_weight is None else \
            torch.tensor(np.asarray(linear_weight), dtype=torch.float32).reshape(n_out, len(linear_idx))
        b0 = torch.tensor(np.asarray(linear_bias if linear_bias is not None else (out_bias or [0.0] * n_out)),
                          dtype=torch.float32).reshape(n_out)
        with torch.no_grad():
            self.linear.weight.copy_(w0)
            self.linear.bias.copy_(b0)
        self.register_buffer("linear_weight0", w0.clone())  # anchor of the penalty

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x[:, self.linear_idx]) + self.mlp(x)

    def anchor_penalty(self) -> torch.Tensor:
        """Squared distance of the linear weights from their starting point (intercepts excluded)."""
        return ((self.linear.weight - self.linear_weight0) ** 2).sum()


# Parameters whose names start with one of these prefixes are not penalised by the weight decay:
# embeddings (like PPML fixed effects) and the linear part of the skip network (like PPML coefficients)
UNPENALISED_PREFIX = ("emb_", "linear.")

Builder = Callable[..., nn.Module]

ARCHITECTURES: dict[str, Builder] = {
    "mlp": lambda p, n_ids, hp, n_out, out_bias, **_: build_mlp(p, hp["depth"], hp["width"], n_out, out_bias),
    "embedding": lambda p, n_ids, hp, n_out, out_bias, **_: EmbeddingNetwork(
        p, n_ids, hp["emb_dim"], hp["depth"], hp["width"], n_out, out_bias),
    "skip": lambda p, n_ids, hp, n_out, out_bias, linear_idx, linear_weight=None, linear_bias=None, **_: SkipNetwork(
        p, linear_idx, hp["depth"], hp["width"], n_out, out_bias, linear_weight, linear_bias),
}
