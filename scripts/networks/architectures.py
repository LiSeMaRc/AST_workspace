"""Network architectures: functions of the input tensor returning n_out output indices per row.

To add an architecture (e.g. a learned skip connection):
1. write a builder `my_builder(p, n_ids, hp, n_out, out_bias) -> nn.Module`
   (p: number of numeric features, n_ids: number of countries, hp: hyperparameters);
2. register it in ARCHITECTURES;
3. add a NetworkVariant using it in scripts/networks/variants.py.
Its output weights should start at zero, so that training starts from the intercepts (or the offset).
"""
from __future__ import annotations

from typing import Callable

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


# Parameters whose names start with this prefix are not penalised by the weight decay
UNPENALISED_PREFIX = "emb_"

Builder = Callable[[int, int, dict, int, "list[float] | None"], nn.Module]

ARCHITECTURES: dict[str, Builder] = {
    "mlp": lambda p, n_ids, hp, n_out, out_bias: build_mlp(p, hp["depth"], hp["width"], n_out, out_bias),
    "embedding": lambda p, n_ids, hp, n_out, out_bias: EmbeddingNetwork(
        p, n_ids, hp["emb_dim"], hp["depth"], hp["width"], n_out, out_bias),
}
