import pandas as pd
import numpy as np

from sklearn.linear_model import PoissonRegressor




#===========================================================
# Poisson GLM
#===========================================================

def fit_pred_ppml(
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]], 
    positive_only: bool = False         
    ) -> tuple[dict[str, PoissonRegressor], dict[str, np.ndarray]]:
    """Fit unpenalised PPML for each specification and predict on the matching test set.

    Parameters
    ----------
    splits : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), for one seed.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    positive_only : bool, default False
        Fit on positive training flows only (part 2 of the two-part model).

    Returns
    -------
    models : dict[str, PoissonRegressor]
        Fitted model of each specification.
    preds : dict[str, np.ndarray]
        Predicted expected flows on all test pairs of each specification.
    """
    models, preds = {}, {}
    for name, (design, feats) in specs.items():
        X_tr, X_te, y_tr, _ = splits[design]
        keep = (y_tr > 0) if positive_only else np.full(len(y_tr), True)
        models[name] = (PoissonRegressor(alpha=0, solver="newton-cholesky", max_iter=1000)
                        .fit(X_tr.loc[keep, feats], y_tr[keep]))
        preds[name] = models[name].predict(X_te[feats])
    return models, preds


def coef_table_ppml(
        coefs: dict[str, pd.Series], 
        features: list[str], 
        dummies: list[str]
        ) -> pd.DataFrame:
    """Coefficient table by specification, with dummies reported as exp(beta) - 1.

    Parameters
    ----------
    coefs : dict[str, pd.Series]
        Specification name -> coefficients indexed by feature name.
    features : list[str]
        Features shown, in order (FE dummies are left out).
    dummies : list[str]
        Binary features, reported as exp(beta) - 1.

    Returns
    -------
    table : pd.DataFrame
        One row per feature, one column per specification; NaN where a feature is absent.
    """
    return (
        pd.DataFrame(coefs)
        .loc[features]
        .apply(lambda col: col.where(~col.index.isin(dummies), np.exp(col) - 1))
        .rename(columns={"B": "B, C"})
        .round(3)
    )