import pandas as pd
import numpy as np
from sklearn.metrics import (mean_poisson_deviance, d2_tweedie_score, mean_squared_error, mean_absolute_error, roc_auc_score, log_loss)

def evaluate(y, y_pred):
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
        Poisson deviance, D2, RMSE, MAE, RMSE on log1p, Spearman correlation.
    """
    return {
        "poisson_dev": mean_poisson_deviance(y, y_pred),
        "D2": d2_tweedie_score(y, y_pred, power=1),
        "rmse": np.sqrt(mean_squared_error(y, y_pred)),
        "mae": mean_absolute_error(y, y_pred),
        "rmsle": np.sqrt(mean_squared_error(np.log1p(y), np.log1p(y_pred))),
        "spearman": pd.Series(y.values).corr(pd.Series(y_pred), method="spearman"),
        "auc_trade": roc_auc_score(y > 0, y_pred),                  # ranking of zeros vs positive flows
        "share_pred_on_zeros": y_pred[y.values == 0].sum() / y_pred.sum(),
    }