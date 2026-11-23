import pandas as pd
import numpy as np

from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from scripts.traintestsplit import design_folds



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



def fit_pred_ridge(splits: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
                   specs: dict[str, tuple[str, list[str]]], alphas: np.ndarray,
                   n_folds: int = 5, seed: int | None = None
                   ) -> tuple[dict[str, GridSearchCV], dict[str, np.ndarray]]:
    """Tune ridge PPML by design-specific CV, refit on the training set and predict the test set.

    Parameters
    ----------
    splits : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), as returned by make_splits.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list). A "C" spec reuses the model of the
        "B" spec (same training set), so "B" must come before "C".
    alphas : np.ndarray
        Grid of penalty strengths.
    n_folds : int, default 5
        Number of CV folds.
    seed : int, optional
        Seed for the CV folds.

    Returns
    -------
    searches : dict[str, GridSearchCV]
        Fitted grid search of each spec (best alpha in best_params_, CV curve in cv_results_).
    preds : dict[str, np.ndarray]
        Test predictions of each spec.
    """
    # Standardise, then penalised Poisson GLM: the scaler is refitted within each CV fold
    ridge = Pipeline([("scale", StandardScaler()),
                      ("ppml", PoissonRegressor(solver="newton-cholesky", max_iter=1000))])

    searches, preds = {}, {}
    for name, (design, feats) in specs.items():
        X_tr, X_te, y_tr, _ = splits[design]
        if design == "C":  # same training set as B: no need to tune again
            searches[name] = searches["B"]
        else:
            # Grid search over alpha:
            # 1. for each alpha and each fold, fit the pipeline (scaler + Poisson) on the fold's
            #    training rows and compute the deviance on its validation rows
            # 2. average the validation scores over folds and keep the best alpha
            #    (best_params_; all scores stored in cv_results_)
            # 3. refit the pipeline with the best alpha on the whole training set (best_estimator_)
            searches[name] = GridSearchCV(
                ridge, {"ppml__alpha": alphas}, cv=design_folds(X_tr, design, n_folds, seed),
                scoring="neg_mean_poisson_deviance",  # sklearn maximises: negated deviance
                n_jobs=-1
            ).fit(X_tr[feats], y_tr)
        # Predict with best_estimator_ (test data scaled with the training mean and std)
        preds[name] = searches[name].predict(X_te[feats])
    return searches, preds