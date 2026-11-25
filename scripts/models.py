
import pandas as pd
import numpy as np

from sklearn.linear_model import PoissonRegressor, LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor

from scripts.traintestsplit import design_folds
from scripts.evaluation import evaluate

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



def fit_pred_logit(
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    C: float = 1.0
    ) -> tuple[dict[str, Pipeline], dict[str, np.ndarray]]:
    """Fit a logistic regression of P(trade > 0) for each specification and predict on the matching test set.

    Parameters
    ----------
    splits : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), for one seed.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    C : float, default 1.0
        Inverse L2 penalty strength on standardised features (weak penalty, avoids separation).

    Returns
    -------
    models : dict[str, Pipeline]
        Fitted pipeline (scaler + logit) of each specification.
    probs : dict[str, np.ndarray]
        Predicted probability of trading on all test pairs of each specification.
    """
    # Standardise, then penalised logit: the penalty treats all coefficients alike
    logit = Pipeline([("scale", StandardScaler()),
                      ("logit", LogisticRegression(C=C, solver="newton-cholesky", max_iter=1000))])

    models, probs = {}, {}
    for name, (design, feats) in specs.items():
        X_tr, X_te, y_tr, _ = splits[design]
        models[name] = clone(logit).fit(X_tr[feats], y_tr > 0)
        probs[name] = models[name].predict_proba(X_te[feats])[:, 1]  # column 1 = P(trade > 0)
    return models, probs



def compute_rob_check(
    split: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    ridge_specs: dict[str, tuple[str, list[str]]],
    alphas: np.ndarray,
    seed: int
    ) -> pd.DataFrame:
    """Fit PPML, ridge PPML and the two-part model on one split and evaluate them on its test sets.

    Parameters
    ----------
    split : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), for one seed.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list), for PPML and the two-part model.
    ridge_specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list) for ridge, with the same names as specs.
    alphas : np.ndarray
        Grid of ridge penalty strengths.
    seed : int
        Seed for the ridge CV folds.

    Returns
    -------
    metrics : pd.DataFrame
        One row per (model, design), one column per metric.
    """
    y_te = {n: split[d][3] for n, (d, _) in specs.items()}
    _, p_ppml = fit_pred_ppml(split, specs)
    _, p_ridge = fit_pred_ridge(split, ridge_specs, alphas, seed=seed)  # CV rerun on each split
    _, p_logit = fit_pred_logit(split, specs)
    _, p_pos = fit_pred_ppml(split, specs, positive_only=True)
    preds_split = {"PPML": p_ppml, "Ridge (full)": p_ridge,
                   "Two-part": {n: p_logit[n] * p_pos[n] for n in specs}}
    return pd.concat({m: pd.DataFrame({n: evaluate(y_te[n], p[n]) for n in specs}).T
                      for m, p in preds_split.items()}, names=["model", "design"])


#===========================================================
# Random Forest
#===========================================================

class PoissonRandomForest(RandomForestRegressor):
    def predict(self, X, *args, **kwargs):
        return np.clip(super().predict(X, *args, **kwargs), 1e-6, None)


def fit_pred_rf(splits: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
                   specs: dict[str, tuple[str, list[str]]], param_grid: dict[str,list], n_estimators: int = 300,
                   n_folds: int = 5, seed: int | None = None
                   ) -> tuple[dict[str, GridSearchCV], dict[str, np.ndarray]]:
    """Tune a Poisson random forest by design-specific CV, refit on the training set and predict the test set.

    Parameters
    ----------
    splits : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), as returned by make_splits.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list). Designs B and C share the same
        training set, so a B and a C spec with the same features share one fitted search
        (in either order).
    param_grid : dict[str, list]
        Hyperparameters to tune -> values to try, e.g.
        {"max_features": [0.33, 0.5, 1.0], "min_samples_leaf": [1, 5, 20, 50]}.
    n_estimators : int, default 300
        Number of trees in each forest (fixed, not tuned).
    n_folds : int, default 5
        Number of CV folds.
    seed : int, optional
        Seed for the CV folds and the forests.

    Returns
    -------
    searches : dict[str, GridSearchCV]
        Fitted grid search of each spec (best hyperparameters in best_params_, CV scores
        in cv_results_, forest refitted on the whole training set in best_estimator_).
    preds : dict[str, np.ndarray]
        Test predictions of each spec (strictly positive: clipped at 1e-6 by PoissonRandomForest).

    Notes
    -----
    The country codes (iso3_o, iso3_d) must be in X_train, because design_folds uses them
    to build the folds, but the forests are fitted on the listed features only.
    """
    default_forest = PoissonRandomForest(n_estimators=n_estimators, criterion="poisson",random_state=seed)
    searches, preds = {}, {}
    cache = {}
    for name, (design, feats) in specs.items():
        X_tr, X_te, y_tr, _ = splits[design]
        feats_tup = tuple(feats)
        if design == "C" and cache.get(("B",feats_tup)):
            searches[name] = cache[("B",feats_tup)]
        elif design == "B" and cache.get(("C",feats_tup)):
            searches[name] = cache[("C",feats_tup)]

        else:
            searches[name] = GridSearchCV(
                default_forest, param_grid, cv=design_folds(X_tr, design, n_folds, seed),
                scoring="neg_mean_poisson_deviance",  # sklearn maximises: negated deviance
                n_jobs=-1
            ).fit(X_tr[feats], y_tr)
            cache[(design, feats_tup)] = searches[name]
        # Predict with best_estimator_ 
        preds[name] = searches[name].predict(X_te[feats])
    return searches, preds
            


        