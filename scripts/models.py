
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import time
from typing import Any


from sklearn.linear_model import PoissonRegressor, LogisticRegression
from sklearn.model_selection import GridSearchCV, ParameterGrid
from xgboost import XGBRegressor, XGBClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone, BaseEstimator, is_classifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier
from sklearn.metrics import mean_poisson_deviance, log_loss
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler

from scripts.traintestsplit import design_folds
from scripts.evaluation import evaluate, evaluate_specs

import plotly.express as px
from pathlib import Path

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

class PoissonRandomForest(RandomForestRegressor): # Probably not necessary but doesn't hurt because Scikit Learn has already something similar implemented when you use criterion = Poisson
    def predict(self, X, *args, **kwargs):
        return np.clip(super().predict(X, *args, **kwargs), 1e-6, None)


ForestModel = type[PoissonRandomForest]|type[RandomForestClassifier]
def fit_pred_rf_fixed(
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    params: dict[str, Any],
    n_estimators: int = 200,
    positive_only: bool = False,
    estimator: ForestModel = PoissonRandomForest,
    seed: int | None = None,
    ) -> tuple[dict[str, ForestModel], dict[str, np.ndarray]]:
    """Fit a random forest with fixed hyperparameters (no CV) on each training set and predict the test sets.

    Used to refit a forest with hyperparameters already selected by fit_pred_rf (e.g. with new
    features), and to fit the two parts of the two-part model: a regressor on positive flows
    (positive_only=True) and a classifier of the probability of trading (estimator=RandomForestClassifier).

    Parameters
    ----------
    splits : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), as returned by make_splits.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list). Designs B and C share the same training set,
        so a B and a C spec with the same features share one fitted forest (in either order).
    params : dict[str, Any]
        Hyperparameters passed to the estimator, including the criterion, e.g.
        {"criterion": "poisson", "max_features": 1.0, "min_samples_leaf": 1} for the regressor,
        {"criterion": "log_loss", "max_features": 1.0, "min_samples_leaf": 20} for the classifier.
    n_estimators : int, default 200
        Number of trees in each forest.
    positive_only : bool, default False
        Fit on positive training flows only (part 2 of the two-part model). Predictions are still
        made for all test pairs, since they are needed to combine the two parts.
    estimator : estimator : ForestModel, default PoissonRandomForest, default PoissonRandomForest
        Forest class to fit. With a classifier (e.g. RandomForestClassifier), the target becomes
        1(flow > 0) and the predictions are the probabilities of a positive flow.
    seed : int, optional
        Random state of the forests.

    Returns
    -------
    models : dict[str, type[PoissonRandomForest]|type[RandomForestClassifier]]
        Fitted forest of each spec (B and C specs with the same features share the same object).
    preds : dict[str, np.ndarray]
        Test predictions of each spec: expected flows for a regressor (strictly positive with
        PoissonRandomForest), P(flow > 0) for a classifier.

    Notes
    -----
    The forests use all cores (n_jobs=-1). The country codes (iso3_o, iso3_d) may be in X_train
    and X_test, but the forests only see the listed features.
    """
    preds = {}
    forests = {} 
    is_classi = issubclass(estimator, RandomForestClassifier)
    for name, (design, features) in specs.items():
        tuple_feats = tuple(features)
        if design == "C" and forests.get(("B",tuple_feats)):
            forests[(design, tuple_feats)] = forests[("B",tuple_feats)]
        elif design == "B" and forests.get(("C",tuple_feats)):
            forests[(design, tuple_feats)] = forests[("C",tuple_feats)]

        else:
            X_tr, _ , y_tr, _ = splits[design]
            keep = (y_tr > 0) if positive_only else np.full(len(y_tr), True)
            target = (y_tr > 0) if is_classi else y_tr
            forests[(design, tuple_feats)] = estimator(
                **params,
                n_estimators=n_estimators,
                oob_score=True, n_jobs=-1, random_state=seed,
            ).fit(X_tr.loc[keep, features], target[keep])
        if is_classi:
            preds[(design, tuple_feats)] = forests[(design, tuple_feats)].predict_proba(splits[design][1][features])[:,1]
        else :
            preds[(design, tuple_feats)] = forests[(design, tuple_feats)].predict(splits[design][1][features])
    return (
        {name : forests[(design, tuple(features))] for name, (design, features) in specs.items()}, 
        {name : preds[(design, tuple(features))] for name, (design, features) in specs.items()}
    )


def fit_pred_rf(
    splits: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    param_grid: dict[str, list],
    n_estimators: int = 300,
    n_folds: int = 5,
    seed: int | None = None,
    estimator: ForestModel = PoissonRandomForest,
    fixed_params: dict[str, Any] | None = None,
    scoring: str = "neg_mean_poisson_deviance",
    ) -> tuple[dict[str, GridSearchCV], dict[str, np.ndarray]]:
    """Tune a random forest by design-specific CV, refit on the training set and predict the test set.

    By default, a Poisson random forest scored by the Poisson deviance. With a classifier
    (estimator=RandomForestClassifier), the target becomes 1(flow > 0), the CV scores the predicted
    probabilities (e.g. scoring="neg_log_loss") and the predictions are probabilities of a positive flow.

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
    estimator : ForestModel, default PoissonRandomForest
        Forest class to tune: PoissonRandomForest for flows, RandomForestClassifier for P(flow > 0).
    fixed_params : dict[str, Any], optional
        Hyperparameters fixed for every combination of the grid, including the criterion;
        {"criterion": "poisson"} if None. E.g. {"criterion": "log_loss"} for the classifier.
    scoring : str, default "neg_mean_poisson_deviance"
        CV score maximised by the grid search (scikit-learn scores are negated losses),
        e.g. "neg_log_loss" for the classifier.

    Returns
    -------
    searches : dict[str, GridSearchCV]
        Fitted grid search of each spec (best hyperparameters in best_params_, CV scores
        in cv_results_, forest refitted on the whole training set in best_estimator_).
    preds : dict[str, np.ndarray]
        Test predictions of each spec: expected flows for a regressor (strictly positive with
        PoissonRandomForest), P(flow > 0) for a classifier.

    Notes
    -----
    The country codes (iso3_o, iso3_d) must be in X_train, because design_folds uses them
    to build the folds, but the forests are fitted on the listed features only.
    Parallelism is on the grid search (n_jobs=-1), not inside the forests.
    """
    fixed_params = fixed_params or {"criterion": "poisson"}
    default_forest = estimator(**fixed_params, n_estimators=n_estimators, random_state=seed)
    is_classi = issubclass(estimator, RandomForestClassifier)
    searches, preds = {}, {}
    for name, (design, features) in specs.items():
        tuple_feats = tuple(features)
        if design == "C" and searches.get(("B", tuple_feats)):
            searches[(design, tuple_feats)] = searches[("B", tuple_feats)]
        elif design == "B" and searches.get(("C", tuple_feats)):
            searches[(design, tuple_feats)] = searches[("C", tuple_feats)]

        else:
            X_tr, _, y_tr, _ = splits[design]
            target = (y_tr > 0) if is_classi else y_tr
            searches[(design, tuple_feats)] = GridSearchCV(
                default_forest, param_grid, cv=design_folds(X_tr, design, n_folds, seed),
                scoring=scoring,  # sklearn maximises: negated loss
                n_jobs=-1
            ).fit(X_tr[features], target)
        # Predict with best_estimator_ (refitted on the whole training set), on this design's own test set
        if is_classi:
            preds[(design, tuple_feats)] = searches[(design, tuple_feats)].predict_proba(splits[design][1][features])[:, 1]
        else:
            preds[(design, tuple_feats)] = searches[(design, tuple_feats)].predict(splits[design][1][features])
    return (
        {name: searches[(design, tuple(features))] for name, (design, features) in specs.items()},
        {name: preds[(design, tuple(features))] for name, (design, features) in specs.items()}
    )


#===========================================================
# Boosting (XGBoost)
#===========================================================

def ppml_log_pred(X_fit: pd.DataFrame, y_fit: pd.Series, X_new: list[pd.DataFrame],
                  feats: list[str]) -> list[np.ndarray]:
    """Fit unpenalised PPML and return its linear predictor on new data (starting margin of the hybrid model).

    Parameters
    ----------
    X_fit : pd.DataFrame
        Rows used to estimate beta.
    y_fit : pd.Series
        Flows of these rows.
    X_new : list[pd.DataFrame]
        Data sets on which the linear predictor is computed.
    feats : list[str]
        PPML features.

    Returns
    -------
    margins : list[np.ndarray]
        ln of the PPML prediction (x'beta, intercept included) for each data set of X_new.
    """
    ppml = PoissonRegressor(alpha=0, solver="newton-cholesky", max_iter=1000).fit(X_fit[feats], y_fit)
    return [np.log(ppml.predict(X[feats])) for X in X_new]

def prep_boost_data(
    split: tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series],
    design: str,
    task: str = "poisson",
    positive_only: bool = False,
    n_folds: int = 5,
    cat_cols: tuple[str, ...] = ("iso3_o", "iso3_d"),
    seed: int | None = None
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, list[tuple[np.ndarray, np.ndarray]]]:
    """Select training rows and target, build the CV folds, and encode categorical columns.

    Parameters
    ----------
    split : tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]
        (X_train, X_test, y_train, y_test) of one design.
    design : str
        "A", "B" or "C", sets how the CV folds are built.
    task : str, default "poisson"
        "poisson": flows as target. "logistic": binary target 1(X > 0).
    positive_only : bool, default False
        Keep positive training flows only (part 2 of the two-part model).
    n_folds : int, default 5
        Number of CV folds.
    cat_cols : tuple[str, ...], default ("iso3_o", "iso3_d")
        Columns encoded as categories, with the training categories (e.g. add legal_new_o, legal_new_d).
    seed : int, optional
        Seed for the CV folds.

    Returns
    -------
    X_tr : pd.DataFrame
        Training features, cat_cols as categories.
    X_te : pd.DataFrame
        Test features, with the training categories (unseen values become NaN).
    y_tr : pd.Series
        Training target.
    folds : list[tuple[np.ndarray, np.ndarray]]
        (train, validation) row positions of each fold.
    """
    X_tr, X_te, y_tr, _ = split

    # Part 2 of the two-part model: positive flows only. Part 1: binary target
    keep = (y_tr > 0).values if positive_only else np.full(len(y_tr), True)
    X_tr, y_tr = X_tr[keep], y_tr[keep]
    if task == "logistic":
        y_tr = (y_tr > 0).astype(int)

    # Folds built on the raw country codes, before they become categories
    folds = design_folds(X_tr, design, n_folds, seed)

    # Categorical columns with the training categories in both sets
    cats = {c: pd.CategoricalDtype(sorted(X_tr[c].unique())) for c in cat_cols}
    return X_tr.astype(cats), X_te.astype(cats), y_tr, folds

def fit_xgb(
    X: pd.DataFrame,
    y: pd.Series,
    feats: list[str],
    task: str,
    params: dict,
    base_margin: np.ndarray | None = None
    ) -> XGBRegressor | XGBClassifier:
    """Fit a Poisson or logistic XGBoost model, starting from the mean of y or from a given margin.

    Parameters
    ----------
    X : pd.DataFrame
        Features (all columns; only feats are used).
    y : pd.Series
        Target.
    feats : list[str]
        Features of the spec.
    task : str
        "poisson" (count:poisson) or "logistic" (binary:logistic).
    params : dict
        XGBoost parameters (fixed settings, hyperparameters, n_estimators).
    base_margin : np.ndarray, optional
        Starting value F_0 of each row (hybrid model); replaces base_score.

    Returns
    -------
    model : XGBRegressor | XGBClassifier
        Fitted model.
    """
    # F_0 = ln(mean flow) (Poisson) or ln(n+/n-) (logistic), ignored if base_margin is given
    model = (XGBRegressor(objective="count:poisson", base_score=y.mean(), **params) if task == "poisson"
             else XGBClassifier(objective="binary:logistic", base_score=y.mean(), **params))
    return model.fit(X[feats], y, base_margin=base_margin)

def predict_xgb(
    model: XGBRegressor | XGBClassifier,
    X: pd.DataFrame,
    feats: list[str],
    base_margin: np.ndarray | None = None,
    T: int | None = None
    ) -> np.ndarray:
    """Predict expected flows (Poisson) or probabilities of trading (logistic) with the first T trees.

    Parameters
    ----------
    model : XGBRegressor | XGBClassifier
        Fitted model.
    X : pd.DataFrame
        Features (all columns; only feats are used).
    feats : list[str]
        Features of the spec.
    base_margin : np.ndarray, optional
        Starting value F_0 of each row, as in the fit.
    T : int, optional
        Number of trees used; all trees if None.

    Returns
    -------
    pred : np.ndarray
        Predicted expected flows or probabilities.
    """
    kw = dict(base_margin=base_margin, iteration_range=(0, T) if T else None)
    return (model.predict_proba(X[feats], **kw)[:, 1] if isinstance(model, XGBClassifier)
            else model.predict(X[feats], **kw))

def cv_boost(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    feats: list[str],
    task: str,
    params: dict,
    grid: list[dict],
    n_trees: list[int],
    ppml_feats: list[str] | None = None
    ) -> pd.DataFrame:
    """Validation score of each (hyperparameters, number of trees) candidate, averaged over folds.

    Parameters
    ----------
    X_tr : pd.DataFrame
        Training features.
    y_tr : pd.Series
        Training target.
    folds : list[tuple[np.ndarray, np.ndarray]]
        (train, validation) row positions of each fold.
    feats : list[str]
        Features of the spec.
    task : str
        "poisson" (scored by Poisson deviance) or "logistic" (scored by log loss).
    params : dict
        Fixed XGBoost settings.
    grid : list[dict]
        Hyperparameter candidates.
    n_trees : list[int]
        Numbers of trees compared, all scored from one fit with max(n_trees) trees.
    ppml_feats : list[str], optional
        PPML features of the hybrid starting point, re-estimated in each fold.

    Returns
    -------
    cv : pd.DataFrame
        One row per (candidate, T): mean and std of the score, hyperparameter values.
    """
    score = mean_poisson_deviance if task == "poisson" else log_loss  # lower is better
    rows = []
    t0 = time.time()
    for k, (tr, va) in enumerate(folds):
        X_a, X_v, y_a, y_v = X_tr.iloc[tr], X_tr.iloc[va], y_tr.iloc[tr], y_tr.iloc[va]
        # Hybrid: PPML on the fold's training rows only, so validation pairs stay unseen
        m_a, m_v = ppml_log_pred(X_a, y_a, [X_a, X_v], ppml_feats) if ppml_feats else (None, None)
        for c, p in enumerate(grid):
            model = fit_xgb(X_a, y_a, feats, task, {**params, **p, "n_estimators": max(n_trees)}, m_a)
            for T in n_trees:
                rows.append({"cand": c, "n_trees": T, "fold": k,
                             "score": score(y_v, predict_xgb(model, X_v, feats, m_v, T))})
        print(f"fold {k + 1}/{len(folds)} done ({time.time() - t0:.0f} s)")
    return (
        pd.DataFrame(rows)
        .groupby(["cand", "n_trees"])["score"].agg(["mean", "std"])
        .reset_index()
        .join(pd.DataFrame(grid), on="cand")  # hyperparameter values of each candidate
    )


def fit_pred_boost(
    split: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    grids: dict[str, tuple[dict[str, list], list[int]]],
    nu: float = 0.1,
    task: str = "poisson",
    positive_only: bool = False,
    monotone: dict[str, int] | None = None,
    ppml_specs: dict[str, list[str]] | None = None,
    cat_cols: tuple[str, ...] = ("iso3_o", "iso3_d"),
    n_folds: int = 5,
    seed: int | None = None,
    cv_path: Path | None = None,
    run_cv: bool = True
    ) -> tuple[dict[str, pd.DataFrame], dict[str, XGBRegressor | XGBClassifier], dict[str, np.ndarray]]:
    """Tune XGBoost by design-specific CV (or reload the CV), refit on the training set and predict the test set.

    Parameters
    ----------
    split : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), as returned by make_splits.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    grids : dict[str, tuple[dict[str, list], list[int]]]
        Design -> (tree hyperparameters -> values, numbers of trees compared). B and C must
        have the same grid: B and C specs with the same features and PPML start share one CV.
    nu : float, default 0.1
        Learning rate (fixed).
    task : str, default "poisson"
        "poisson" or "logistic" (part 1 of the two-part model).
    positive_only : bool, default False
        Fit on positive flows only (part 2 of the two-part model).
    monotone : dict[str, int], optional
        Feature -> +1 / -1 monotone constraint; features absent from a spec are ignored.
    ppml_specs : dict[str, list[str]], optional
        Specification name -> PPML features of the starting point (hybrid model).
    cat_cols : tuple[str, ...], default ("iso3_o", "iso3_d")
        Columns encoded as categories.
    n_folds : int, default 5
        Number of CV folds.
    seed : int, optional
        Seed for the folds and XGBoost.
    cv_path : Path, optional
        CSV file of the CV tables: written after a CV run, read if run_cv is False.
    run_cv : bool, default True
        Run the CV, or reload it from cv_path and only refit the selected models.

    Returns
    -------
    cvs : dict[str, pd.DataFrame]
        CV table of each spec: one row per (candidate, T), mean and std of the score, hyperparameters.
    models : dict[str, XGBRegressor | XGBClassifier]
        Model refitted with the best candidate on the whole training set.
    preds : dict[str, np.ndarray]
        Test predictions of each spec.
    """
    saved = None if run_cv else {n: g.drop(columns="spec").reset_index(drop=True)
                                 for n, g in pd.read_csv(cv_path).groupby("spec")}
    cvs, models, preds, cache = {}, {}, {}, {}
    for name, (design, feats) in specs.items():
        param_grid, n_trees = grids[design]
        X_tr, X_te, y_tr, folds = prep_boost_data(split[design], design, task=task, positive_only=positive_only,
                                                  n_folds=n_folds, cat_cols=cat_cols, seed=seed)
        ppml_feats = ppml_specs[name] if ppml_specs else None

        # Fixed settings: histogram trees, learning rate, monotone constraints on the spec's features
        params = dict(learning_rate=nu, tree_method="hist", enable_categorical=True, random_state=seed, n_jobs=-1,
                      monotone_constraints={f: s for f, s in (monotone or {}).items() if f in feats} or None)

        # Run the CV once per (training set, features, PPML start), or reload it
        key = ("BC" if design in ("B", "C") else design, tuple(feats), tuple(ppml_feats or ()))
        if saved is not None:
            cvs[name] = saved[name]
        else:
            if key not in cache:
                print(f"CV {name}")
                cache[key] = cv_boost(X_tr, y_tr, folds, feats, task, params, list(ParameterGrid(param_grid)),
                                      n_trees, ppml_feats)
            cvs[name] = cache[key]

        # Best candidate, read from its hyperparameter values (integers back to int, e.g. max_depth)
        best = cvs[name].loc[cvs[name]["mean"].idxmin()]
        hp = {k: int(best[k]) if float(best[k]).is_integer() else float(best[k]) for k in param_grid}

        # Refit on the whole training set and predict the test set
        m_tr, m_te = ppml_log_pred(X_tr, y_tr, [X_tr, X_te], ppml_feats) if ppml_feats else (None, None)
        models[name] = fit_xgb(X_tr, y_tr, feats, task, {**params, **hp, "n_estimators": int(best["n_trees"])}, m_tr)
        preds[name] = predict_xgb(models[name], X_te, feats, m_te)

    # Save the CV tables after a fresh run (one row per spec, candidate and T)
    if run_cv and cv_path is not None:
        pd.concat(cvs, names=["spec", "row"]).reset_index(level="spec").to_csv(cv_path, index=False)
    return cvs, models, preds


# Lower bounds of the parameter space: a selected value there is not a reason to extend the grid
NATURAL_BOUNDS = {"max_depth": 1, "min_child_weight": 0, "reg_lambda": 0, "weight_decay": 0, "depth": 1}

def cv_best(
    cvs: dict[str, pd.DataFrame],
    specs: dict[str, tuple[str, list[str]]],
    grids: dict[str, tuple[dict[str, list], list[int]]],
    iter_col: str = "n_trees"
    ) -> pd.DataFrame:
    """Selected candidate of each spec, with the hyperparameters selected on an edge of their grid.

    Parameters
    ----------
    cvs : dict[str, pd.DataFrame]
        CV table of each spec, as returned by fit_pred_boost.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    grids : dict[str, tuple[dict[str, list], list[int]]]
        Design -> (hyperparameter grid, numbers of trees), as passed to fit_pred_boost.
    iter_col : str, default "n_trees". 
        Column of the iteration count ("epochs" for networks).

    Returns
    -------
    best : pd.DataFrame
        One row per spec: T, mean and std of the CV score, hyperparameters, and "edges", the
        tuned parameters selected on the min or max of their grid (natural bounds excluded).
    """
    rows = {}
    for name, cv in cvs.items():
        best = cv.loc[cv["mean"].idxmin()]
        grid, n_trees = grids[specs[name][0]]
        space = {**grid, iter_col: n_trees}
        edges = [p for p, v in space.items()
                 if len(v) > 1 and best[p] in (min(v), max(v)) and best[p] != NATURAL_BOUNDS.get(p)]
        rows[name] = {**best.drop("cand").to_dict(),
                "se": best["std"] / np.sqrt(5) / best["mean"],  # SE of the CV mean, relative to the mean
                "edges": ", ".join(edges)}
    return pd.DataFrame(rows).T


def plot_cv_profile(cvs: dict[str, pd.DataFrame], labels: dict[str, str], cap: float = 0.1) -> go.Figure:
    """Heatmap of CV profiles: for each spec and each value of each hyperparameter, the best CV score
    (minimised over the other hyperparameters), as a gap to the spec's minimum.

    Parameters
    ----------
    cvs : dict[str, pd.DataFrame]
        CV table of each spec (leave out C, which shares the CV of B).
    labels : dict[str, str]
        Hyperparameter (a grid column or "n_trees") -> short label, in the order of the columns.
    cap : float, default 0.1
        Gap given the darkest colour (larger gaps are saturated, their value is still printed).

    Returns
    -------
    fig : go.Figure
        Rows: specs. Columns: "label = value". Cells: CV score / spec minimum - 1 (0% = selected value).
    """
    cv = pd.concat(cvs, names=["spec", "row"]).reset_index()
    prof = (
        pd.concat([cv.groupby(["spec", p], as_index=False)["mean"].min()  # profile along p
                   .rename(columns={p: "value"})
                   .assign(k=i, col=lambda d, p=p: labels[p] + " = " + d["value"].map("{:g}".format))
                   for i, p in enumerate(labels)])
        .sort_values(["k", "value"])  # columns by hyperparameter, then by value
        .assign(gap=lambda d: d["mean"] / d.groupby("spec")["mean"].transform("min") - 1)
    )
    fig = px.imshow(prof.pivot(index="spec", columns="col", values="gap").loc[list(cvs), prof["col"].unique()],
                    text_auto=".1%", zmin=0, zmax=cap, aspect="auto",
                    labels={"x": "", "y": "", "color": "Above minimum"})
    fig.update_coloraxes(colorbar_tickformat=".0%")
    # Room for long labels: margins fitted to the labels, tilted column labels, wider figure
    fig.update_layout(width=1200, height=450)
    fig.update_xaxes(tickangle=-45, automargin=True)
    fig.update_yaxes(automargin=True)
    return fig


def plot_importance_boost(model: XGBRegressor | XGBClassifier, title: str, n: int = 15) -> go.Figure:
    """Bar chart of the share of total gain of the n most important features of a fitted XGBoost model.

    Parameters
    ----------
    model : XGBRegressor | XGBClassifier
        Fitted model.
    title : str
        Figure title.
    n : int, default 15
        Number of features shown.

    Returns
    -------
    fig : go.Figure
        Horizontal bars: share of the total loss reduction from splits on each feature.
    """
    importance = (
        pd.Series(model.get_booster().get_score(importance_type="total_gain"))
        .pipe(lambda s: s / s.sum())
        .nlargest(n)
        .sort_values()
        .rename_axis("feature")
        .reset_index(name="share")
    )
    
    fig = px.bar(importance, x="share", y="feature", orientation="h", text_auto=".1%", title=title,
                 labels={"share": "Share of total gain", "feature": ""})
    fig.update_yaxes(automargin=True)  # left margin fitted to the longest feature name
    return fig

def selected_hps(cvs: dict[str, pd.DataFrame], specs: dict[str, tuple[str, list[str]]],
                 grids: dict[str, tuple[dict[str, list], list[int]]]) -> dict[str, dict]:
    """Hyperparameters selected by CV for each spec, in the format of XGBoost.

    Parameters
    ----------
    cvs : dict[str, pd.DataFrame]
        CV table of each spec, as returned by fit_pred_boost.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    grids : dict[str, tuple[dict[str, list], list[int]]]
        Design -> (hyperparameter grid, numbers of trees), as passed to fit_pred_boost.

    Returns
    -------
    hps : dict[str, dict]
        Specification name -> {n_estimators, max_depth, min_child_weight, reg_lambda}.
    """
    best = cv_best(cvs, specs, grids)
    return {n: {"n_estimators": int(r["n_trees"]), "max_depth": int(r["max_depth"]),
                "min_child_weight": float(r["min_child_weight"]), "reg_lambda": float(r["reg_lambda"])}
            for n, r in best.iterrows()}


def fit_pred_boost_fixed(
    split: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    hps: dict[str, dict],
    nu: float = 0.1,
    task: str = "poisson",
    positive_only: bool = False,
    monotone: dict[str, int] | None = None,
    ppml_specs: dict[str, list[str]] | None = None,
    seed: int | None = None
    ) -> dict[str, np.ndarray]:
    """Fit XGBoost with given hyperparameters (no CV) on each spec and predict its test set.

    Parameters
    ----------
    split : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), for one seed.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    hps : dict[str, dict]
        Specification name -> hyperparameters, as returned by selected_hps.
    nu : float, default 0.1
        Learning rate.
    task : str, default "poisson"
        "poisson" or "logistic" (part 1 of the two-part model).
    positive_only : bool, default False
        Fit on positive flows only (part 2 of the two-part model).
    monotone : dict[str, int], optional
        Feature -> +1 / -1 monotone constraint; features absent from a spec are ignored.
    ppml_specs : dict[str, list[str]], optional
        Specification name -> PPML features of the starting point (hybrid model).
    seed : int, optional
        Seed for XGBoost.

    Returns
    -------
    preds : dict[str, np.ndarray]
        Test predictions of each spec.
    """
    preds, cache = {}, {}
    for name, (design, feats) in specs.items():
        X_tr, X_te, y_tr, _ = prep_boost_data(split[design], design, task=task,
                                              positive_only=positive_only, seed=seed)
        ppml_feats = ppml_specs[name] if ppml_specs else None
        m_tr, m_te = ppml_log_pred(X_tr, y_tr, [X_tr, X_te], ppml_feats) if ppml_feats else (None, None)

        # B and C share their training set: fit once, predict both test sets
        key = ("BC" if design in ("B", "C") else design, tuple(feats))
        if key not in cache:
            params = dict(learning_rate=nu, tree_method="hist", enable_categorical=True, random_state=seed,
                          n_jobs=-1, **hps[name],
                          monotone_constraints={f: s for f, s in (monotone or {}).items() if f in feats} or None)
            cache[key] = fit_xgb(X_tr, y_tr, feats, task, params, m_tr)
        preds[name] = predict_xgb(cache[key], X_te, feats, m_te)
    return preds


def compute_rob_check_boost(
    split: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    ppml_specs: dict[str, list[str]],
    hps: dict[str, dict[str, dict]],
    monotone: dict[str, int],
    nu: float,
    seed: int
    ) -> pd.DataFrame:
    """Fit PPML and the four boosting variants with fixed hyperparameters on one split and evaluate them.

    Parameters
    ----------
    split : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), for one seed.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list) of the boosting models.
    ppml_specs : dict[str, list[str]]
        Specification name -> PPML features (PPML baseline and hybrid starting point).
    hps : dict[str, dict[str, dict]]
        Variant ("gb", "mono", "hyb", "p1", "p2") -> hyperparameters of each spec.
    monotone : dict[str, int]
        Monotone constraints of the constrained variant.
    nu : float
        Learning rate.
    seed : int
        Seed for XGBoost.

    Returns
    -------
    metrics : pd.DataFrame
        One row per (model, design), one column per metric.
    """
    kw = dict(nu=nu, seed=seed)
    p1 = fit_pred_boost_fixed(split, specs, hps["p1"], task="logistic", **kw)
    p2 = fit_pred_boost_fixed(split, specs, hps["p2"], positive_only=True, **kw)
    preds = {
        "PPML": fit_pred_ppml(split, {n: (d, ppml_specs[n]) for n, (d, _) in specs.items()})[1],
        "Boosting": fit_pred_boost_fixed(split, specs, hps["gb"], **kw),
        "Boosting (monotone)": fit_pred_boost_fixed(split, specs, hps["mono"], monotone=monotone, **kw),
        "Boosting (hybrid)": fit_pred_boost_fixed(split, specs, hps["hyb"], ppml_specs=ppml_specs, **kw),
        "Boosting (two-part)": {n: p1[n] * p2[n] for n in specs},
    }
    return evaluate_specs(split, specs, preds)


#===========================================================
# NEURAL NETWORKS
#==========================================================


def build_network(p: int, depth: int, width: int, n_out: int = 1,
                  out_bias: list[float] | None = None) -> nn.Sequential:
    """Build a feedforward ReLU network returning n_out indices per row (one per part of the model).

    Parameters
    ----------
    p : int
        Number of input features (size of the input layer).
    depth : int
        Number of hidden layers (0: no hidden layer, i.e. PPML or two-part PPML).
    width : int
        Number of neurons in each hidden layer (ignored if depth = 0).
    n_out : int, default 1
        Number of output neurons: 1 (log of the rescaled expected flow) or 2 (two-part network:
        log-odds of trading, log of the rescaled expected positive flow).
    out_bias : list[float], optional
        Starting values of the output intercepts; zeros if None.

    Returns
    -------
    net : nn.Sequential
        Linear + ReLU blocks, then n_out output neurons without activation.
        The output weights start at zero, so the initial indices are the intercepts for every row.
    """
    # Architecture (m_0, m_1, ..., m_L): input size, then `depth` hidden layers of equal width
    sizes = [p] + [width] * depth

    # Hidden layers: Linear computes the pre-activation W z + b, ReLU the activation
    layers = []
    for m_in, m_out in zip(sizes[:-1], sizes[1:]):  # consecutive pairs (m_{l-1}, m_l)
        layers += [nn.Linear(m_in, m_out), nn.ReLU()]

    # Output neurons without activation: the inverse links (exp, sigmoid) are applied in the loss and in predict_network
    layers.append(nn.Linear(sizes[-1], n_out))
    net = nn.Sequential(*layers)

    # He initialisation of the hidden weights
    for layer in net[:-1:2]:  # hidden Linear layers (even positions, output layer excluded)
        nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
        nn.init.zeros_(layer.bias)  # centred pre-activations; random weights already break the symmetry

    # Output weights at zero: every row starts at the intercepts (mean flow, or PPML in the hybrid network)
    nn.init.zeros_(net[-1].weight)
    with torch.no_grad():
        net[-1].bias.copy_(torch.tensor(out_bias or [0.0] * n_out))
    return net


def two_part_log_pred(X_fit: pd.DataFrame, y_fit: pd.Series, X_new: list[pd.DataFrame],
                      feats: list[str]) -> list[np.ndarray]:
    """Fit the two-part PPML (logit + PPML on positive flows) and return both linear predictors on new data.

    Parameters
    ----------
    X_fit : pd.DataFrame
        Rows used to estimate both parts.
    y_fit : pd.Series
        Flows of these rows.
    X_new : list[pd.DataFrame]
        Data sets on which the linear predictors are computed.
    feats : list[str]
        Features of both parts.

    Returns
    -------
    margins : list[np.ndarray]
        For each data set of X_new, an (n, 2) array: log-odds of trading, ln of the PPML positive-flow prediction.
    """
    # Part 1: same logit as fit_pred_logit; decision_function returns the log-odds
    logit = Pipeline([("scale", StandardScaler()),
                      ("logit", LogisticRegression(C=1.0, solver="newton-cholesky", max_iter=1000))]
                     ).fit(X_fit[feats], y_fit > 0)
    # Part 2: PPML on positive flows only
    pos = (y_fit > 0).values
    m_pos = ppml_log_pred(X_fit[pos], y_fit[pos], X_new, feats)
    return [np.column_stack([logit.decision_function(X[feats]), m]) for X, m in zip(X_new, m_pos)]



def predict_network(fit: dict, X: pd.DataFrame, offset: np.ndarray | None = None,
                    return_prob: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Predict expected flows E[X | x] with a fitted network (one-part or two-part, with or without embeddings).

    Parameters
    ----------
    fit : dict
        Output of train_network: {"net", "scaler", "s", "ids"}.
    X : pd.DataFrame
        Features, unstandardised (the training scaler is applied here), with the id columns if embeddings are used.
    offset : np.ndarray, optional
        Hybrid network: ln of the PPML prediction, shape (n,), or the two-part PPML
        linear predictors, shape (n, 2), flows in thousands of USD.
    return_prob : bool, default False
        Two-part network: also return the predicted probabilities of trading.

    Returns
    -------
    mu : np.ndarray
        Predicted expected flows, in thousands of USD.
    p : np.ndarray
        Predicted probabilities of trading (only if return_prob, two-part network).
    """
    # Number of output neurons, read from the last Linear layer (1: one-part, 2: two-part)
    n_out = [m for m in fit["net"].modules() if isinstance(m, nn.Linear)][-1].out_features

    # Standardise the features with the training means and sds (no refit: no information from X leaks in);
    # the id columns, if any, are appended unchanged
    num = fit["scaler"].feature_names_in_
    X_t = torch.tensor(np.column_stack([fit["scaler"].transform(X[num]), X[fit["ids"]]]), dtype=torch.float32)

    # Hybrid network: offsets on the scale of the rescaled target; only the flow index is rescaled by s
    log_s = np.log(fit["s"]) * (np.array([0, 1]) if n_out == 2 else 1)
    off = (0 if offset is None
           else torch.tensor(np.asarray(offset) - log_s, dtype=torch.float32).reshape(len(X), n_out))

    # Forward pass in evaluation mode (no backpropagation here, just inference)
    fit["net"].eval()
    with torch.no_grad():
        index = (fit["net"](X_t) + off).numpy().astype(np.float64)  # (n, n_out)

    # Inverse links in float64 (float32 exp underflows to 0 for very negative indices)
    if n_out == 2:
        p = 1 / (1 + np.exp(-index[:, 0]))                 # probability of trading
        mu = p * fit["s"] * np.exp(index[:, 1])            # x expected positive flow, back to thousands of USD
    else:
        p, mu = None, fit["s"] * np.exp(index[:, 0])
    # Floor at 1e-6 as for the random forest, since the Poisson deviance needs strictly positive predictions
    mu = np.clip(mu, 1e-6, None)
    return (mu, p) if return_prob else mu


def train_network(X_tr: pd.DataFrame, y_tr: pd.Series, depth: int, width: int,
                  weight_decay: float, epochs: int, seed: int,
                  X_val: pd.DataFrame | None = None, y_val: pd.Series | None = None,
                  offset_tr: np.ndarray | None = None, offset_val: np.ndarray | None = None,
                  batch_size: int = 4096, lr: float = 1e-2, max_norm: float = 1.0,
                  two_part: bool = False, lambda2: float = 1.0,
                  emb_dim: int = 0, id_cols: tuple[str, str] = ("id_o", "id_d")) -> tuple[dict, pd.DataFrame]:
    """Train a Poisson (or two-part) network, with optional country embeddings, by mini-batch Adam.

    Parameters
    ----------
    X_tr : pd.DataFrame
        Training features, unstandardised (with the id columns if emb_dim > 0).
    y_tr : pd.Series
        Training flows, in thousands of USD.
    depth : int
        Number of hidden layers.
    width : int
        Neurons per hidden layer.
    weight_decay : float
        Weight decay of Adam (0: no penalty); also shrinks the embeddings.
    epochs : int
        Number of passes over the training rows.
    seed : int
        Seed of the initialisation and of the mini-batch shuffling.
    X_val : pd.DataFrame, optional
        Validation features; if given, the validation deviance is recorded after each epoch.
    y_val : pd.Series, optional
        Validation flows.
    offset_tr : np.ndarray, optional
        Hybrid network: PPML offset of each training row, shape (n,), or (n, 2) for the two-part network.
    offset_val : np.ndarray, optional
        Same for the validation rows.
    batch_size : int, default 4096
        Mini-batch size.
    lr : float, default 1e-2
        Learning rate of Adam.
    max_norm : float, default 1.0
        Gradient clipping threshold.
    two_part : bool, default False
        Two output heads: logistic loss on all rows + lambda2 x Poisson loss on positive rows.
    lambda2 : float, default 1.0
        Weight of the positive-flow part of the loss (two-part network only).
    emb_dim : int, default 0
        Dimension k of the exporter and importer embeddings (0: no embeddings). Design A only.
    id_cols : tuple[str, str], default ("id_o", "id_d")
        Integer country ids of the exporter and the importer, used if emb_dim > 0.

    Returns
    -------
    fit : dict
        {"net": fitted network, "scaler": StandardScaler of the features, "s": target scale, "ids": id columns}.
    curve : pd.DataFrame
        One row per epoch: epoch, train_dev and (if validation data) val_dev,
        mean Poisson deviances of the combined prediction, in thousands of USD.
    """
    torch.manual_seed(seed)  # covers the initialisation and the mini-batch shuffling
    n_out = 2 if two_part else 1

    # Standardise the features with the training rows only; the ids are kept as integers (never standardised)
    ids = list(id_cols) if emb_dim else []
    num = [c for c in X_tr.columns if c not in ids]
    scaler = StandardScaler().fit(X_tr[num])
    X_t = torch.tensor(np.column_stack([scaler.transform(X_tr[num]), X_tr[ids]]), dtype=torch.float32)

    # Divide the target by its mean
    s = y_tr.mean()
    y_t = torch.tensor(y_tr.values / s, dtype=torch.float32)

    # Offsets of shape (n, n_out); only the flow index is rescaled by s
    log_s = np.log(s) * (np.array([0, 1]) if two_part else 1)
    off_t = (torch.zeros(len(y_t), n_out) if offset_tr is None
             else torch.tensor(np.asarray(offset_tr) - log_s, dtype=torch.float32).reshape(len(y_t), n_out))

    # Starting intercepts: mean flow (one-part), or P(trade) = d and E[X/s | X > 0] = 1/d (two-part);
    # zeros in the hybrid network, which then starts exactly at (two-part) PPML
    d = (y_tr > 0).mean()
    out_bias = [np.log(d / (1 - d)), -np.log(d)] if two_part and offset_tr is None else None

    # Network: with embeddings, one vector per country (ids from 0 to the largest training id)
    if emb_dim:
        n_ids = int(X_tr[ids].max().max()) + 1
        net = EmbeddingNetwork(len(num), n_ids, emb_dim, depth, width, n_out, out_bias)
    else:
        net = build_network(len(num), depth, width, n_out, out_bias)

    poisson = nn.PoissonNLLLoss(log_input=True, full=False)  # mean of exp(a) - y a
    bce = nn.BCEWithLogitsLoss()     
    # Weight decay on the network weights only: the embeddings are not penalised, like the fixed effects of PPML
    groups = [{"params": [p for n, p in net.named_parameters() if not n.startswith("emb_")]}]
    if emb_dim:
        groups.append({"params": [p for n, p in net.named_parameters() if n.startswith("emb_")],
                       "weight_decay": 0.0})
    optimizer = optim.Adam(groups, lr=lr, weight_decay=weight_decay)                        # mean logistic loss, from the log-odds

    fit = {"net": net, "scaler": scaler, "s": s, "ids": ids}

    curve = []
    for epoch in range(epochs):
        # One pass over the training rows in random mini-batches (indices reshuffled at every epoch)
        net.train()
        perm = torch.randperm(len(y_t))
        for i in range(0, len(y_t), batch_size):
            idx = perm[i:i + batch_size]
            optimizer.zero_grad()                       # erase previous gradients
            out = net(X_t[idx]) + off_t[idx]            # forward pass: (b, n_out) indices
            if two_part:
                # Logistic loss on all rows (head 1) + weighted Poisson loss on positive rows (head 2)
                pos = y_t[idx] > 0
                loss = bce(out[:, 0], pos.float()) + lambda2 * poisson(out[pos, 1], y_t[idx][pos])
            else:
                loss = poisson(out[:, 0], y_t[idx])
            loss.backward()                                       # backpropagation, down to the embeddings
            nn.utils.clip_grad_norm_(net.parameters(), max_norm)  # cap the gradient norm
            optimizer.step()                                      # one Adam step

        # Deviances of the combined prediction after this epoch (learning curves, choice of epochs)
        row = {"epoch": epoch + 1,
               "train_dev": mean_poisson_deviance(y_tr, predict_network(fit, X_tr, offset_tr))}
        if X_val is not None:
            row["val_dev"] = mean_poisson_deviance(y_val, predict_network(fit, X_val, offset_val))
        curve.append(row)
    return fit, pd.DataFrame(curve)

def cv_network(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    folds: list[tuple[np.ndarray, np.ndarray]],
    feats: list[str],
    grid: list[dict],
    epochs: list[int],
    batch_size: int = 4096,
    max_norm: float = 1.0,
    ppml_feats: list[str] | None = None,
    seed: int | None = None,
    two_part: bool = False
    ) -> pd.DataFrame:
    """Validation deviance of each (hyperparameters, number of epochs) candidate, averaged over folds.

    Parameters
    ----------
    X_tr : pd.DataFrame
        Training features (with iso3_o, iso3_d if folds were built from them).
    y_tr : pd.Series
        Training flows, in thousands of USD.
    folds : list[tuple[np.ndarray, np.ndarray]]
        (train, validation) row positions of each fold, from design_folds.
    feats : list[str]
        Features of the spec.
    grid : list[dict]
        Hyperparameter candidates, with keys among depth, width, weight_decay, lr, lambda2.
    epochs : list[int]
        Numbers of epochs compared, all scored from one training of max(epochs) epochs.
    batch_size : int, default 4096
        Mini-batch size (fixed).
    max_norm : float, default 1.0
        Gradient clipping threshold (fixed).
    ppml_feats : list[str], optional
        PPML features of the hybrid starting point, re-estimated in each fold.
    seed : int, optional
        Seed of the initialisation and of the mini-batch shuffling.
    two_part : bool, default False
        Two-part network (hybrid start: two-part PPML instead of PPML).

    Returns
    -------
    cv : pd.DataFrame
        One row per (candidate, epochs): mean and std over folds of the validation deviance,
        mean training deviance (train_mean), hyperparameter values.
    """
    offset_fn = two_part_log_pred if two_part else ppml_log_pred  # starting point of the hybrid network
    curves = []
    t0 = time.time()
    for k, (tr, va) in enumerate(folds):
        X_a, X_v, y_a, y_v = X_tr.iloc[tr], X_tr.iloc[va], y_tr.iloc[tr], y_tr.iloc[va]
        # Hybrid: PPML on the fold's training rows only, so validation pairs stay unseen
        m_a, m_v = offset_fn(X_a, y_a, [X_a, X_v], ppml_feats) if ppml_feats else (None, None)
        for c, p in enumerate(grid):
            # One training of max(epochs) epochs gives the validation deviance after every epoch
            _, curve = train_network(X_a[feats], y_a, **p, epochs=max(epochs), seed=seed,
                                     X_val=X_v[feats], y_val=y_v, offset_tr=m_a, offset_val=m_v,
                                     batch_size=batch_size, max_norm=max_norm, two_part=two_part)
            curves.append(curve.assign(cand=c, fold=k))
        print(f"fold {k + 1}/{len(folds)} done ({time.time() - t0:.0f} s)")
    return (
        pd.concat(curves)
        .query("epoch in @epochs")
        .rename(columns={"epoch": "epochs"})
        .groupby(["cand", "epochs"])
        .agg(mean=("val_dev", "mean"), std=("val_dev", "std"), train_mean=("train_dev", "mean"))
        .reset_index()
        .join(pd.DataFrame(grid), on="cand")  # hyperparameter values of each candidate
    )


def fit_pred_network(
    split: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
    specs: dict[str, tuple[str, list[str]]],
    grids: dict[str, tuple[dict[str, list], list[int]]],
    ppml_specs: dict[str, list[str]] | None = None,
    batch_size: int = 4096,
    max_norm: float = 1.0,
    n_folds: int = 5,
    seed: int | None = None,
    cv_dir: Path | None = None,
    run_cv: bool = True,
    two_part: bool = False
    ) -> tuple[dict[str, pd.DataFrame], dict[str, dict], dict[str, np.ndarray]] | \
         tuple[dict[str, pd.DataFrame], dict[str, dict], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Tune a Poisson (or two-part) network by design-specific CV (or reload the CV), refit on the training set and predict the test set.

    Parameters
    ----------
    split : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), as returned by make_splits.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    grids : dict[str, tuple[dict[str, list], list[int]]]
        Design -> (hyperparameters -> values, numbers of epochs compared). B and C must have
        the same grid: B and C specs with the same features and PPML start share one CV and one fit.
    ppml_specs : dict[str, list[str]], optional
        Specification name -> PPML features of the starting point (hybrid network).
    batch_size : int, default 4096
        Mini-batch size (fixed).
    max_norm : float, default 1.0
        Gradient clipping threshold (fixed).
    n_folds : int, default 5
        Number of CV folds.
    seed : int, optional
        Seed for the folds, the initialisation and the shuffling.
    cv_dir : Path, optional
        Folder of the CV tables, one CSV per spec, written as soon as each CV is done.
    run_cv : bool, default True
        Rerun every CV; if False, reload the specs already saved in cv_dir and run only the missing ones.
    two_part : bool, default False
        Two-part network with a shared representation (grid may include lambda2).

    Returns
    -------
    cvs : dict[str, pd.DataFrame]
        CV table of each spec: one row per (candidate, epochs), as returned by cv_network.
    fits : dict[str, dict]
        Network refitted with the best candidate on the whole training set (output of train_network).
    preds : dict[str, np.ndarray]
        Test predictions of each spec, in thousands of USD.
    probs : dict[str, np.ndarray]
        Test probabilities of trading of each spec (only returned if two_part).
    """
    if cv_dir is not None:
        cv_dir.mkdir(parents=True, exist_ok=True)
    offset_fn = two_part_log_pred if two_part else ppml_log_pred  # starting point of the hybrid network
    cvs, fits, preds, probs, cv_cache, fit_cache = {}, {}, {}, {}, {}, {}
    for name, (design, feats) in specs.items():
        param_grid, epochs = grids[design]
        X_tr, X_te, y_tr, _ = split[design]
        ppml_feats = ppml_specs[name] if ppml_specs else None

        # Reload a saved CV, or run it once per (training set, features, PPML start) and save it at once
        key = ("BC" if design in ("B", "C") else design, tuple(feats), tuple(ppml_feats or ()))
        path = cv_dir / f"cv_{name}.csv" if cv_dir is not None else None
        if not run_cv and path is not None and path.exists():
            cvs[name] = pd.read_csv(path)
        else:
            if key not in cv_cache:
                print(f"CV {name}")
                folds = design_folds(X_tr, design, n_folds, seed)  # built on iso3_o, iso3_d
                cv_cache[key] = cv_network(X_tr, y_tr, folds, feats, list(ParameterGrid(param_grid)), epochs,
                                           batch_size, max_norm, ppml_feats, seed, two_part)
            cvs[name] = cv_cache[key]
            if path is not None:
                cvs[name].to_csv(path, index=False)  # a later crash keeps this spec

        # Best (candidate, epochs), hyperparameters back to int where integer (depth, width)
        best = cvs[name].loc[cvs[name]["mean"].idxmin()]
        hp = {k: int(best[k]) if float(best[k]).is_integer() else float(best[k]) for k in param_grid}

        # Refit on the whole training set for the selected number of epochs (once for B and C)
        m_tr, m_te = offset_fn(X_tr, y_tr, [X_tr, X_te], ppml_feats) if ppml_feats else (None, None)
        if key not in fit_cache:
            fit_cache[key], _ = train_network(X_tr[feats], y_tr, **hp, epochs=int(best["epochs"]), seed=seed,
                                              offset_tr=m_tr, batch_size=batch_size, max_norm=max_norm,
                                              two_part=two_part)
        fits[name] = fit_cache[key]
        preds[name], probs[name] = predict_network(fits[name], X_te[feats], m_te, return_prob=True)
    return (cvs, fits, preds, probs) if two_part else (cvs, fits, preds)

def network_summary(fits: dict[str, dict], X: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Layer sizes, number of parameters and share of dead neurons of each fitted network.

    Parameters
    ----------
    fits : dict[str, dict]
        Specification name -> output of train_network.
    X : dict[str, pd.DataFrame]
        Specification name -> training features (with the id columns for embeddings).

    Returns
    -------
    summary : pd.DataFrame
        One row per spec: layers (e.g. "36 → 64 → 64 → 1"), n_params, and dead_share, the share
        of hidden neurons whose output is 0 on every training row.
    """
    rows = {}
    for name, fit in fits.items():
        linears = [layer for layer in fit["net"].modules() if isinstance(layer, nn.Linear)]
        sizes = [linears[0].in_features] + [layer.out_features for layer in linears]  # (m_0, ..., m_L, 1)

        # Record, for each ReLU layer, the neurons positive on at least one training row
        alive = []
        hooks = [m.register_forward_hook(lambda _m, _inp, out: alive.append((out > 0).any(dim=0)))
                 for m in fit["net"].modules() if isinstance(m, nn.ReLU)]

        # Same input as in predict_network: standardised features, then the ids unchanged
        num = fit["scaler"].feature_names_in_
        X_t = torch.tensor(np.column_stack([fit["scaler"].transform(X[name][num]), X[name][fit["ids"]]]),
                           dtype=torch.float32)
        fit["net"].eval()
        with torch.no_grad():
            fit["net"](X_t)
        for h in hooks:
            h.remove()

        rows[name] = {"layers": " -> ".join(map(str, sizes)),
                      "n_params": sum(p.numel() for p in fit["net"].parameters()),
                      "dead_share": 1 - torch.cat(alive).float().mean().item()}
    return pd.DataFrame(rows).T


def plot_cv_curve(cv: pd.DataFrame, title: str) -> go.Figure:
    """Training and validation deviance against epochs for the selected candidate, averaged over folds.

    Parameters
    ----------
    cv : pd.DataFrame
        CV table of one spec, as returned by cv_network.
    title : str
        Figure title.

    Returns
    -------
    fig : go.Figure
        Two lines (training, validation); dashed vertical line at the selected number of epochs.
    """
    best = cv.loc[cv["mean"].idxmin()]
    curve = (
        cv.query("cand == @best.cand")
        .melt(id_vars="epochs", value_vars=["train_mean", "mean"], var_name="set", value_name="deviance")
        .replace({"set": {"train_mean": "training", "mean": "validation"}})
    )
    fig = px.line(curve, x="epochs", y="deviance", color="set", log_y=True, title=title,
                  labels={"deviance": "Mean Poisson deviance (thousands of USD)", "epochs": "epoch", "set": ""})
    fig.add_vline(x=best["epochs"])  # early stopping: minimum of the validation curve
    return fig


class EmbeddingNetwork(nn.Module):
    """Feedforward network whose input is the features plus a learned vector for the exporter and the importer.

    Parameters
    ----------
    p : int
        Number of standardised features; the input has two more columns, the exporter and importer ids.
    n_ids : int
        Number of countries (ids run from 0 to n_ids - 1).
    emb_dim : int
        Embedding dimension k.
    depth : int
        Number of hidden layers.
    width : int
        Neurons per hidden layer.
    n_out : int, default 1
        Number of output neurons (2 for the two-part network).
    out_bias : list[float], optional
        Starting values of the output intercepts; zeros if None.
    """
    def __init__(self, p: int, n_ids: int, emb_dim: int, depth: int, width: int,
                 n_out: int = 1, out_bias: list[float] | None = None):
        super().__init__()
        # E^exp and E^imp: one row of k numbers per country (PyTorch stores the vectors as rows)
        self.emb_o = nn.Embedding(n_ids, emb_dim)
        self.emb_d = nn.Embedding(n_ids, emb_dim)
        # Small random starting vectors: countries differ from the start, but the features dominate at first
        for emb in (self.emb_o, self.emb_d):
            nn.init.normal_(emb.weight, std=0.1)
        # Same feedforward network as before, on the features and the two vectors
        self.mlp = build_network(p + 2 * emb_dim, depth, width, n_out, out_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Look up the two country vectors, concatenate them with the features, apply the network.

        Parameters
        ----------
        x : torch.Tensor
            (n, p + 2) inputs: standardised features, then exporter id and importer id.

        Returns
        -------
        index : torch.Tensor
            (n, n_out) output indices.
        """
        ids = x[:, -2:].long()  # ids were stored as floats in the input tensor
        z0 = torch.cat([x[:, :-2], self.emb_o(ids[:, 0]), self.emb_d(ids[:, 1])], dim=1)
        return self.mlp(z0)
    

def country_embeddings(fit: dict, countries: np.ndarray) -> pd.DataFrame:
    """Exporter and importer vectors of a fitted embedding network, one row per (side, country).

    Parameters
    ----------
    fit : dict
        Output of train_network with emb_dim > 0.
    countries : np.ndarray
        ISO3 codes sorted alphabetically, in the order of the ids.

    Returns
    -------
    emb : pd.DataFrame
        Columns side ("exporter" or "importer"), iso3, dim_0, ..., dim_{k-1}.
    """
    return (
        pd.concat({side: pd.DataFrame(emb.weight.detach().numpy(), index=countries[:emb.num_embeddings])
                         .add_prefix("dim_")
                   for side, emb in [("exporter", fit["net"].emb_o), ("importer", fit["net"].emb_d)]},
                  names=["side", "iso3"])
        .reset_index()
    )