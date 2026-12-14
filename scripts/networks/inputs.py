"""From DataFrames to tensors: feature scaling, target rescaling, country ids and offsets.

Everything a network needs to see its data the same way at training and at prediction time is
stored in one fitted `InputEncoder`, learned on the training rows only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler


@dataclass
class InputEncoder:
    """Scaling learned on the training rows, applied identically to any later data set.

    Attributes
    ----------
    scaler : StandardScaler
        Means and standard deviations of the numeric features (training rows only).
    id_cols : list[str]
        Integer country-id columns (embedding networks), appended unscaled after the numeric features.
    target_scale : float
        s, the mean training flow. The network learns X / s, predictions are multiplied back by s.
        This keeps the initial gradients mu - X of order 1 (otherwise training explodes).
    """
    scaler: StandardScaler
    id_cols: list[str]
    target_scale: float

    @classmethod
    def fit(cls, X: pd.DataFrame, y: pd.Series, id_cols: tuple[str, ...] = ()) -> "InputEncoder":
        """Learn the feature scaling and the target scale on the training rows."""
        id_cols = list(id_cols)
        numeric = [c for c in X.columns if c not in id_cols]
        return cls(scaler=StandardScaler().fit(X[numeric]), id_cols=id_cols, target_scale=y.mean())

    @property
    def numeric_cols(self) -> list[str]:
        return list(self.scaler.feature_names_in_)

    @property
    def n_numeric(self) -> int:
        return len(self.numeric_cols)

    def features(self, X: pd.DataFrame) -> torch.Tensor:
        """(n, p + n_ids) float tensor: standardised numeric features, then the raw ids."""
        scaled = self.scaler.transform(X[self.numeric_cols])
        return torch.tensor(np.column_stack([scaled, X[self.id_cols]]), dtype=torch.float32)

    def target(self, y: pd.Series) -> torch.Tensor:
        """Rescaled flows X / s."""
        return torch.tensor(y.values / self.target_scale, dtype=torch.float32)

    def offsets(self, offset: np.ndarray | None, n: int, scaled_outputs: np.ndarray) -> torch.Tensor | float:
        """Offsets added to the network output (hybrid networks), on the scale of the rescaled target.

        Parameters
        ----------
        offset : np.ndarray or None
            Log-scale starting point, shape (n,) or (n, n_out), in thousands of USD. None: no offset.
        n : int
            Number of rows.
        scaled_outputs : np.ndarray
            1 for each output on the log-flow scale (shifted by -ln s), 0 otherwise (log-odds).

        Returns
        -------
        torch.Tensor of shape (n, n_out), or 0.0 when there is no offset.
        """
        if offset is None:
            return 0.0
        n_out = len(scaled_outputs)
        shifted = np.asarray(offset) - np.log(self.target_scale) * (scaled_outputs if n_out > 1 else 1)
        return torch.tensor(shifted, dtype=torch.float32).reshape(n, n_out)
