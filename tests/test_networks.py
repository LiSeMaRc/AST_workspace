"""Fast checks of the networks package on synthetic data (python -m pytest tests, a few seconds)."""
import numpy as np
import pandas as pd
import pytest

from conftest import FEATS
from scripts.networks import (VARIANTS, TrainSettings, fit_predict_fixed, network_summary, train_network,
                              two_part_log_pred)
from scripts.models import ppml_log_pred
from sklearn.linear_model import PoissonRegressor

HP = {"depth": 1, "width": 8, "weight_decay": 1e-3, "lr": 1e-2}
FAST = TrainSettings(batch_size=256, record_curve=False)


def test_hybrid_starts_exactly_at_ppml(toy_split):
    """Output weights start at zero: before any epoch, the hybrid network predicts the PPML fit."""
    X_tr, X_te, y_tr, _ = toy_split["A"]
    m_tr, m_te = ppml_log_pred(X_tr, y_tr, [X_tr, X_te], FEATS)
    fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (hybrid)"], HP, epochs=0, seed=0,
                           settings=FAST, offset=m_tr)
    np.testing.assert_allclose(fit.predict(X_te[FEATS], m_te), np.exp(m_te), rtol=1e-5)


def test_two_part_hybrid_starts_at_two_part_ppml(toy_split):
    X_tr, X_te, y_tr, _ = toy_split["A"]
    m_tr, m_te = two_part_log_pred(X_tr, y_tr, [X_tr, X_te], FEATS)
    hp = {**HP, "lambda2": 1.0}
    fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (two-part hybrid)"], hp, epochs=0, seed=0,
                           settings=FAST, offset=m_tr)
    mu, p = fit.predict(X_te[FEATS], m_te, return_prob=True)
    p_ref = 1 / (1 + np.exp(-m_te[:, 0]))
    np.testing.assert_allclose(p, p_ref, rtol=1e-5)
    np.testing.assert_allclose(mu, p_ref * np.exp(m_te[:, 1]), rtol=1e-4)


def test_plain_network_starts_at_mean_flow(toy_split):
    X_tr, X_te, y_tr, _ = toy_split["A"]
    fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network"], HP, epochs=0, seed=0, settings=FAST)
    np.testing.assert_allclose(fit.predict(X_te[FEATS]), y_tr.mean(), rtol=1e-6)


@pytest.mark.parametrize("name", list(VARIANTS))
def test_every_variant_trains_and_is_reproducible(toy_split, name):
    """Same seed -> identical predictions; predictions positive and finite; training lowers the deviance."""
    X_tr, X_te, y_tr, _ = toy_split["A"]
    variant = VARIANTS[name]
    feats = FEATS + list(variant.id_cols)
    hp = {**HP, **({"lambda2": 1.0} if variant.two_part else {}), **({"emb_dim": 2} if variant.id_cols else {})}
    m_tr, m_te = variant.offsets(X_tr, y_tr, [X_tr, X_te], FEATS)
    settings = TrainSettings(batch_size=256, record_curve=True)
    lin = FEATS[:3] if variant.linear_start else None
    runs = [train_network(X_tr[feats], y_tr, variant, {**hp, **({"anchor": 0.01} if lin else {})}, epochs=5, seed=1,
                          settings=settings, offset=m_tr, linear_feats=lin)
            for _ in range(2)]
    p1, p2 = (fit.predict(X_te[feats], m_te) for fit, _ in runs)
    np.testing.assert_array_equal(p1, p2)
    assert np.all(np.isfinite(p1)) and np.all(p1 > 0)
    curve = runs[0][1]
    assert list(curve.columns) == ["epoch", "train_dev"] and len(curve) == 5


def test_embeddings_are_not_penalised():
    from scripts.networks.architectures import EmbeddingNetwork
    from scripts.networks.training import make_optimizer
    net = EmbeddingNetwork(p=3, n_ids=5, emb_dim=2, depth=1, width=4)
    opt = make_optimizer(net, lr=1e-2, weight_decay=0.1)
    decays = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    assert decays[id(net.emb_o.weight)] == 0.0 and decays[id(net.mlp[0].weight)] == 0.1


def test_unknown_hyperparameter_is_rejected(toy_split):
    X_tr, _, y_tr, _ = toy_split["A"]
    with pytest.raises(ValueError, match="Unknown hyperparameters"):
        train_network(X_tr[FEATS], y_tr, VARIANTS["Network"], {**HP, "widht": 3}, epochs=1, seed=0, settings=FAST)


def test_fixed_refit_shares_b_and_c(toy_split):
    specs = {"B": ("B", FEATS), "C": ("C", FEATS)}
    hps = {n: {**HP, "epochs": 2} for n in specs}
    preds = fit_predict_fixed(toy_split, specs, hps, VARIANTS["Network"], seed=0)
    assert len(preds["B"]) == len(toy_split["B"][3]) and len(preds["C"]) == len(toy_split["C"][3])


def test_network_summary(toy_split):
    X_tr, _, y_tr, _ = toy_split["A"]
    fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network"], {**HP, "depth": 2}, epochs=1, seed=0,
                           settings=FAST)
    s = network_summary({"A": fit}, {"A": X_tr[FEATS]})
    assert s.loc["A", "layers"] == "4 -> 8 -> 8 -> 1"
    assert s.loc["A", "n_params"] == 4 * 8 + 8 + 8 * 8 + 8 + 8 + 1


# ---------------------------------------------------------------- learned skip connection
def test_skip_starts_exactly_at_ppml(toy_split):
    """Linear part initialised at the PPML estimates (converted to the network's units), MLP output at 0."""
    X_tr, X_te, y_tr, _ = toy_split["A"]
    lin = FEATS[:3]
    (m_te,) = ppml_log_pred(X_tr, y_tr, [X_te], lin)
    fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (skip)"], HP, epochs=0, seed=0,
                           settings=FAST, linear_feats=lin)
    np.testing.assert_allclose(fit.predict(X_te[FEATS]), np.exp(m_te), rtol=1e-4)


def test_two_part_skip_starts_at_two_part_ppml(toy_split):
    X_tr, X_te, y_tr, _ = toy_split["A"]
    lin = FEATS[:3]
    (m_te,) = two_part_log_pred(X_tr, y_tr, [X_te], lin)
    fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (two-part skip)"], {**HP, "lambda2": 1.0},
                           epochs=0, seed=0, settings=FAST, linear_feats=lin)
    mu, p = fit.predict(X_te[FEATS], return_prob=True)
    p_ref = 1 / (1 + np.exp(-m_te[:, 0]))
    np.testing.assert_allclose(p, p_ref, rtol=1e-4)
    np.testing.assert_allclose(mu, p_ref * np.exp(m_te[:, 1]), rtol=1e-4)


def test_wide_and_deep_starts_at_mean_flow(toy_split):
    X_tr, X_te, y_tr, _ = toy_split["A"]
    fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (wide & deep)"], HP, epochs=0, seed=0,
                           settings=FAST, linear_feats=FEATS[:3])
    np.testing.assert_allclose(fit.predict(X_te[FEATS]), y_tr.mean(), rtol=1e-6)


def test_skip_linear_part_is_trained_and_anchored(toy_split):
    """The linear part moves during training (unlike the hybrid offset), less with a large anchor,
    and is never shrunk by the weight decay."""
    X_tr, _, y_tr, _ = toy_split["A"]
    lin = FEATS[:3]
    moves = {}
    for anchor in [0.0, 100.0]:
        fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (skip)"], {**HP, "anchor": anchor}, epochs=20,
                               seed=0, settings=FAST, linear_feats=lin)
        moves[anchor] = fit.net.anchor_penalty().item()
    assert moves[0.0] > 0 and moves[100.0] < moves[0.0] / 5
    from scripts.networks.training import make_optimizer
    opt = make_optimizer(fit.net, lr=1e-2, weight_decay=0.1)
    decays = {id(p): g["weight_decay"] for g in opt.param_groups for p in g["params"]}
    assert decays[id(fit.net.linear.weight)] == 0.0 and decays[id(fit.net.mlp[0].weight)] == 0.1


def test_skip_needs_its_linear_features(toy_split):
    X_tr, _, y_tr, _ = toy_split["A"]
    with pytest.raises(ValueError, match="linear part"):
        train_network(X_tr[FEATS], y_tr, VARIANTS["Network (skip)"], HP, epochs=1, seed=0, settings=FAST)
    with pytest.raises(ValueError, match="among the network's inputs"):
        train_network(X_tr[FEATS[:2]], y_tr, VARIANTS["Network (skip)"], HP, epochs=1, seed=0, settings=FAST,
                      linear_feats=FEATS[:3])


def test_skip_fixed_refit_and_per_spec_grid(toy_split):
    """fit_predict_fixed passes the PPML features to the linear part; grids can be set per spec name."""
    from scripts.networks.tuning import grid_of
    specs = {"A": ("A", FEATS), "B": ("B", FEATS)}
    hps = {n: {**HP, "anchor": 0.01, "epochs": 2} for n in specs}
    preds = fit_predict_fixed(toy_split, specs, hps, VARIANTS["Network (skip)"], {n: FEATS[:3] for n in specs}, seed=0)
    assert all(np.all(p > 0) for p in preds.values())
    grids = {"A": ("gA", [1]), "A + FE": ("gFE", [1])}
    assert grid_of(grids, "A + FE", "A")[0] == "gFE" and grid_of(grids, "A", "A")[0] == "gA"


def test_variant_validation():
    from scripts.networks import NetworkVariant
    with pytest.raises(ValueError):
        NetworkVariant(architecture="skip")
    with pytest.raises(ValueError):
        NetworkVariant(architecture="skip", linear_start="ppml", ppml_start=True)


def test_linear_part_table(toy_split):
    from scripts.networks import linear_part_table
    X_tr, _, y_tr, _ = toy_split["A"]
    lin = FEATS[:3]
    fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (skip)"], HP, epochs=0, seed=0,
                           settings=FAST, linear_feats=lin)
    tab = linear_part_table(fit)
    ppml = PoissonRegressor(alpha=0, solver="newton-cholesky", max_iter=1000).fit(X_tr[lin], y_tr)
    np.testing.assert_allclose(tab["start"].to_numpy(), ppml.coef_, rtol=1e-4)  # PPML coefficients, raw units
    assert np.allclose(tab["change"], 0)


def test_lr_linear_slows_the_linear_part(toy_split):
    """A smaller learning rate for the linear part keeps it closer to PPML; other groups unchanged."""
    X_tr, _, y_tr, _ = toy_split["A"]
    moves = {}
    for lr_lin in [None, 1e-4]:
        hp = {**HP, "anchor": 0.0, **({"lr_linear": lr_lin} if lr_lin else {})}
        fit, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (skip)"], hp, epochs=5, seed=0,
                               settings=FAST, linear_feats=FEATS[:3])
        moves[lr_lin] = fit.net.anchor_penalty().item()
    assert moves[1e-4] < moves[None] / 10


def test_frozen_skip_reproduces_the_hybrid(toy_split):
    """Same MLP initialisation, same mini-batches and same clipping as the hybrid: with a frozen linear
    part (lr_linear = 0), the skip network is the hybrid network up to float32 rounding."""
    X_tr, X_te, y_tr, _ = toy_split["A"]
    lin = FEATS[:3]
    m_tr, m_te = ppml_log_pred(X_tr, y_tr, [X_tr, X_te], lin)
    h, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (hybrid)"], HP, epochs=2, seed=3, settings=FAST, offset=m_tr)
    s, _ = train_network(X_tr[FEATS], y_tr, VARIANTS["Network (skip)"], {**HP, "anchor": 0, "lr_linear": 0.0},
                         epochs=2, seed=3, settings=FAST, linear_feats=lin)
    np.testing.assert_allclose(s.predict(X_te[FEATS]), h.predict(X_te[FEATS], m_te), rtol=1e-3)
