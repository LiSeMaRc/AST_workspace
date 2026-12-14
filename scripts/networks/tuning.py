"""Hyperparameter selection by design-specific cross-validation, final refit and test predictions."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid

from scripts.networks.training import FittedNetwork, TrainSettings, train_network
from scripts.networks.variants import NetworkVariant
from scripts.traintestsplit import design_folds

Split = dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]  # design -> (X_tr, X_te, y_tr, y_te)
Specs = dict[str, tuple[str, list[str]]]                                   # spec name -> (design, features)
Grids = dict[str, tuple[dict[str, list], list[int]]]  # design (or spec name) -> (grid, epochs compared)


def grid_of(grids: Grids, name: str, design: str) -> tuple[dict[str, list], list[int]]:
    """Grid of a spec: grids[spec name] if given, else grids[design]. B and C must share their grid."""
    return grids[name] if name in grids else grids[design]


def _linear_feats(variant: NetworkVariant, ppml_feats: list[str] | None) -> list[str] | None:
    return ppml_feats if variant.linear_start is not None else None


@dataclass
class NetworkResults:
    """Output of tune_fit_predict, one entry per spec.

    cvs : CV table (one row per candidate x number of epochs), as returned by cross_validate.
    fits : network refitted on the whole training set with the selected candidate.
    preds : test predictions (thousands of USD).
    probs : test probabilities of trading (two-part variants only, else empty).
    """
    cvs: dict[str, pd.DataFrame] = field(default_factory=dict)
    fits: dict[str, FittedNetwork] = field(default_factory=dict)
    preds: dict[str, np.ndarray] = field(default_factory=dict)
    probs: dict[str, np.ndarray] = field(default_factory=dict)


def training_set_key(design: str, feats: list[str], ppml_feats: list[str] | None) -> tuple:
    """B and C share their training set: specs with the same key share one CV and one fit."""
    return ("BC" if design in ("B", "C") else design, tuple(feats), tuple(ppml_feats or ()))


def cross_validate(X: pd.DataFrame, y: pd.Series, folds: list[tuple[np.ndarray, np.ndarray]],
                   feats: list[str], grid: list[dict], epochs: list[int], variant: NetworkVariant,
                   ppml_feats: list[str] | None = None, seed: int | None = None,
                   settings: TrainSettings = TrainSettings()) -> pd.DataFrame:
    """Validation deviance of each (candidate, number of epochs), averaged over the folds.

    Each candidate is trained once for max(epochs) epochs per fold; the learning curve gives the
    validation deviance after every epoch. Hybrid starting points are re-fitted on each fold's
    training rows, so validation pairs stay unseen.

    Returns one row per (cand, epochs): mean and std over folds of the validation deviance,
    mean training deviance (train_mean), and the hyperparameter values.
    """
    settings = TrainSettings(settings.batch_size, settings.max_norm, record_curve=True)
    curves, t0 = [], time.time()
    for k, (tr, va) in enumerate(folds):
        X_a, X_v, y_a, y_v = X.iloc[tr], X.iloc[va], y.iloc[tr], y.iloc[va]
        m_a, m_v = variant.offsets(X_a, y_a, [X_a, X_v], ppml_feats)
        for c, hp in enumerate(grid):
            _, curve = train_network(X_a[feats], y_a, variant, hp, max(epochs), seed, settings,
                                     offset=m_a, X_val=X_v[feats], y_val=y_v, offset_val=m_v,
                                     linear_feats=_linear_feats(variant, ppml_feats))
            curves.append(curve.assign(cand=c, fold=k))
        print(f"fold {k + 1}/{len(folds)} done ({time.time() - t0:.0f} s)")
    return (
        pd.concat(curves)
        .query("epoch in @epochs")
        .rename(columns={"epoch": "epochs"})
        .groupby(["cand", "epochs"])
        .agg(mean=("val_dev", "mean"), std=("val_dev", "std"), train_mean=("train_dev", "mean"))
        .reset_index()
        .join(pd.DataFrame(grid), on="cand")
    )


def best_candidate(cv: pd.DataFrame, hp_names: list[str]) -> tuple[dict, int]:
    """Hyperparameters and number of epochs with the lowest mean CV deviance.

    Integer-valued hyperparameters (depth, width, emb_dim) come back as int.
    """
    best = cv.loc[cv["mean"].idxmin()]
    hp = {k: int(best[k]) if float(best[k]).is_integer() else float(best[k]) for k in hp_names}
    return hp, int(best["epochs"])


def selected_hps(cvs: dict[str, pd.DataFrame], specs: Specs, grids: Grids) -> dict[str, dict]:
    """Spec name -> selected hyperparameters, with the number of epochs under the key "epochs"."""
    out = {}
    for name, cv in cvs.items():
        hp, epochs = best_candidate(cv, list(grid_of(grids, name, specs[name][0])[0]))
        out[name] = {**hp, "epochs": epochs}
    return out


def _load_or_run_cv(name: str, key: tuple, cv_dir: Path | None, run_cv: bool, cache: dict, run) -> pd.DataFrame:
    """Reload a saved CV table, or run the CV once per training-set key and save it immediately."""
    path = cv_dir / f"cv_{name}.csv" if cv_dir is not None else None
    if not run_cv and path is not None and path.exists():
        return pd.read_csv(path)
    if key not in cache:
        print(f"CV {name}")
        cache[key] = run()
    if path is not None:
        cache[key].to_csv(path, index=False)  # a later crash keeps this spec
    return cache[key]


def tune_fit_predict(split: Split, specs: Specs, grids: Grids, variant: NetworkVariant,
                     ppml_specs: dict[str, list[str]] | None = None, n_folds: int = 5,
                     seed: int | None = None, cv_dir: Path | None = None, run_cv: bool = True,
                     settings: TrainSettings = TrainSettings()) -> NetworkResults:
    """Tune each spec by design-specific CV (or reload its saved CV), refit on the training set, predict the test set.

    Parameters
    ----------
    split : design -> (X_train, X_test, y_train, y_test), as returned by make_splits.
    specs : spec name -> (design, features).
    grids : design (or spec name, which takes precedence) -> (hyperparameter grid, numbers of epochs
        compared). B and C must share their grid.
    variant : network variant (see VARIANTS).
    ppml_specs : spec name -> PPML features: fixed starting point (hybrid) or trained linear part (skip).
    cv_dir : folder of the CV tables (one CSV per spec). run_cv=False reloads the saved ones.
    """
    if cv_dir is not None:
        cv_dir.mkdir(parents=True, exist_ok=True)
    res, cv_cache, fit_cache = NetworkResults(), {}, {}
    for name, (design, feats) in specs.items():
        grid, epochs = grid_of(grids, name, design)
        X_tr, X_te, y_tr, _ = split[design]
        ppml_feats = ppml_specs[name] if ppml_specs else None
        key = training_set_key(design, feats, ppml_feats)

        res.cvs[name] = _load_or_run_cv(
            name, key, cv_dir, run_cv, cv_cache,
            lambda: cross_validate(X_tr, y_tr, design_folds(X_tr, design, n_folds, seed), feats,
                                   list(ParameterGrid(grid)), epochs, variant, ppml_feats, seed, settings))
        hp, n_epochs = best_candidate(res.cvs[name], list(grid))

        m_tr, m_te = variant.offsets(X_tr, y_tr, [X_tr, X_te], ppml_feats)
        if key not in fit_cache:
            fit_cache[key], _ = train_network(X_tr[feats], y_tr, variant, hp, n_epochs, seed, settings, offset=m_tr,
                                              linear_feats=_linear_feats(variant, ppml_feats))
        res.fits[name] = fit_cache[key]
        res.preds[name], prob = res.fits[name].predict(X_te[feats], m_te, return_prob=True)
        if prob is not None:
            res.probs[name] = prob
    return res


def network_predictor(variant: NetworkVariant, specs: Specs, hps: dict[str, dict],
                      ppml_specs: dict[str, list[str]] | None = None, rename: dict[str, str] | None = None,
                      settings: TrainSettings = TrainSettings(record_curve=False)):
    """Predictor for scripts.robustness.run_robustness: (split, seed) -> {spec name: test predictions}.

    rename : spec name -> name reported in the results (e.g. {"A + emb": "A + FE"} to compare the
        embedding network with the A + FE models on the same test set).
    """
    def predict(split: Split, seed: int) -> dict[str, np.ndarray]:
        preds = fit_predict_fixed(split, specs, hps, variant, ppml_specs, seed, settings)
        return {(rename or {}).get(n, n): p for n, p in preds.items()}
    return predict


def fit_predict_fixed(split: Split, specs: Specs, hps: dict[str, dict], variant: NetworkVariant,
                      ppml_specs: dict[str, list[str]] | None = None, seed: int | None = None,
                      settings: TrainSettings = TrainSettings(record_curve=False)) -> dict[str, np.ndarray]:
    """Refit with given hyperparameters (no CV) and predict each spec's test set. Used for robustness checks.

    hps : spec name -> hyperparameters including "epochs", as returned by selected_hps.
    """
    preds, cache = {}, {}
    for name, (design, feats) in specs.items():
        X_tr, X_te, y_tr, _ = split[design]
        ppml_feats = ppml_specs[name] if ppml_specs else None
        key = training_set_key(design, feats, ppml_feats)
        m_tr, m_te = variant.offsets(X_tr, y_tr, [X_tr, X_te], ppml_feats)
        if key not in cache:
            hp = {k: v for k, v in hps[name].items() if k != "epochs"}
            cache[key], _ = train_network(X_tr[feats], y_tr, variant, hp, hps[name]["epochs"], seed, settings,
                                          offset=m_tr, linear_feats=_linear_feats(variant, ppml_feats))
        preds[name] = cache[key].predict(X_te[feats], m_te)
    return preds
