import pandas as pd
import numpy as np
from sklearn.metrics import (mean_poisson_deviance, d2_tweedie_score, mean_squared_error, mean_absolute_error, roc_auc_score, log_loss, brier_score_loss, accuracy_score)

def evaluate(y: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute out-of-sample metrics for predicted trade flows.

    Parameters
    ----------
    y : pd.Series
        Observed flows.
    y_pred : np.ndarray
        Predicted flows (strictly positive).

    Returns
    -------
    metrics : dict[str, float]
        Poisson deviance, D2, RMSE, MAE, RMSLE, Spearman correlation, and, if the
        test set contains zeros, AUC for trade > 0 and share of predicted trade on zeros.
    """
    metrics = {
        "poisson_dev": mean_poisson_deviance(y, y_pred),
        "D2": d2_tweedie_score(y, y_pred, power=1),
        "rmse": np.sqrt(mean_squared_error(y, y_pred)),
        "mae": mean_absolute_error(y, y_pred),
        "rmsle": np.sqrt(mean_squared_error(np.log1p(y), np.log1p(y_pred))),
        "spearman": pd.Series(y.values).corr(pd.Series(y_pred), method="spearman"),
    }
    # Zero-related checks only make sense when the test set contains zeros
    if (y == 0).any():
        metrics["auc_trade"] = roc_auc_score(y > 0, y_pred)
        metrics["share_pred_on_zeros"] = y_pred[y.values == 0].sum() / y_pred.sum()
    return metrics


def evaluate_participation(y, p):
    """Compute out-of-sample metrics for the predicted probability of trading.

    Parameters
    ----------
    y : pd.Series
        Observed flows (converted to 1 if positive, 0 otherwise).
    p : np.ndarray
        Predicted probabilities of a positive flow.

    Returns
    -------
    metrics : dict[str, float]
        AUC, log-loss, Brier score, accuracy at 0.5, share of positive flows.
    """
    d = (y > 0).astype(int)
    return {
        "auc": roc_auc_score(d, p),
        "log_loss": log_loss(d, p),
        "brier": brier_score_loss(d, p),
        "accuracy": accuracy_score(d, p >= 0.5),
        "share_positive": d.mean(),  # accuracy of always predicting "trade"
    }