"""Poisson feedforward networks for bilateral trade flows.

Modules, from low to high level:
- inputs.py        feature scaling, target rescaling, ids and offsets -> tensors (InputEncoder)
- heads.py         one-part Poisson head / two-part head: loss and inverse link
- architectures.py MLP and embedding network (registry ARCHITECTURES)
- variants.py      named model variants: architecture x head x PPML start (registry VARIANTS)
- training.py      train_network (mini-batch Adam) -> FittedNetwork.predict
- tuning.py        design-specific CV, selection, refit (tune_fit_predict), fixed refits (fit_predict_fixed)
- diagnostics.py   network_summary, learning curves, country embeddings
"""
from scripts.networks.architectures import ARCHITECTURES, EmbeddingNetwork, build_mlp
from scripts.networks.diagnostics import country_embeddings, embedding_pca, network_summary, plot_cv_curve
from scripts.networks.heads import PoissonHead, TwoPartHead
from scripts.networks.inputs import InputEncoder
from scripts.networks.training import FittedNetwork, TrainSettings, train_network
from scripts.networks.tuning import (NetworkResults, best_candidate, cross_validate, fit_predict_fixed,
                                     network_predictor, selected_hps, tune_fit_predict)
from scripts.networks.variants import VARIANTS, NetworkVariant, two_part_log_pred
