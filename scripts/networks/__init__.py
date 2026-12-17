"""Poisson feedforward networks for bilateral trade flows.

Modules, from low to high level:
- inputs.py        feature scaling, target rescaling, ids and offsets -> tensors (InputEncoder)
- heads.py         one-part Poisson head / two-part head: loss and inverse link
- architectures.py MLP, embedding network, skip network (registry ARCHITECTURES)
- variants.py      named model variants: architecture x head x PPML start / trained linear part (registry VARIANTS)
- training.py      train_network (mini-batch Adam) -> FittedNetwork.predict
- tuning.py        design-specific CV, selection, refit (tune_fit_predict), fixed refits (fit_predict_fixed)
- diagnostics.py   network_summary, learning curves, country embeddings (PCA figure, nearest neighbours)
"""
from scripts.networks.architectures import ARCHITECTURES, EmbeddingNetwork, SkipNetwork, build_mlp
from scripts.networks.diagnostics import (country_embeddings, embedding_neighbours, embedding_pca, linear_part_table,
                                          network_summary, orient_by_size, plot_cv_curve, plot_embedding_pca)
from scripts.networks.heads import PoissonHead, TwoPartHead
from scripts.networks.inputs import InputEncoder
from scripts.networks.training import FittedNetwork, TrainSettings, train_network
from scripts.networks.tuning import (NetworkResults, best_candidate, cross_validate, fit_predict_fixed,
                                     network_predictor, selected_hps, tune_fit_predict)
from scripts.networks.variants import VARIANTS, NetworkVariant, two_part_log_pred
