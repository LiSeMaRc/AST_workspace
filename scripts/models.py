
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
    iter_col: str = "n_trees",
    n_folds: int = 5
    ) -> pd.DataFrame:
    """Selected candidate of each spec, with the hyperparameters selected on an edge of their grid.

    Parameters
    ----------
    cvs : dict[str, pd.DataFrame]
        CV table of each spec, as returned by fit_pred_boost.
    specs : dict[str, tuple[str, list[str]]]
        Specification name -> (design, feature list).
    grids : dict[str, tuple[dict[str, list], list[int]]]
        Design (or spec name, which takes precedence) -> (hyperparameter grid, numbers of trees).
    iter_col : str, default "n_trees"
        Column of the iteration count ("epochs" for networks).
    n_folds : int, default 5
        Number of CV folds, for the standard error of the CV mean.

    Returns
    -------
    best : pd.DataFrame
        One row per spec: T, mean and std of the CV score, hyperparameters, and "edges", the
        tuned parameters selected on the min or max of their grid (natural bounds excluded).
    """
    rows = {}
    for name, cv in cvs.items():
        best = cv.loc[cv["mean"].idxmin()]
        grid, n_trees = grids[name] if name in grids else grids[specs[name][0]]  # per-spec grid, else per design
        space = {**grid, iter_col: n_trees}
        edges = [p for p, v in space.items()
                 if len(v) > 1 and best[p] in (min(v), max(v)) and best[p] != NATURAL_BOUNDS.get(p)]
        rows[name] = {**best.drop("cand").to_dict(),
                "se": best["std"] / np.sqrt(n_folds) / best["mean"],  # SE of the CV mean, relative to the mean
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


# Neural networks: see the scripts.networks package.
