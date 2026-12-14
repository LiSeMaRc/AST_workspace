# AST_workspace
Applied Statistical Learning Project. Prediction of bilateral trade flows with gravity variables.


## Set up for each contributor
git clone <repo>
cd AST_workspace
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env      # then edit WORKSPACE_DATA_DIR to point to your own folder


## Code map (`scripts/`)
| Module | Content |
|---|---|
| `config.py` | data paths (from `.env`), seed, plotly theme `project` |
| `data.py` | preprocessing helpers, `build_model_features` (logs, bilateral features, ids, FE dummies) |
| `traintestsplit.py` | designs A / B / C (`make_splits`) and design-specific CV folds |
| `evaluation.py` | test metrics (`evaluate`), gaps with a baseline (`compare_to_baseline`, `plot_gaps`) |
| `models.py` | PPML, ridge, logit, random forest, boosting; shared CV helpers (`cv_best`, `plot_cv_profile`) |
| `networks/` | Poisson feedforward networks: inputs, heads, architectures, variants, training, tuning, diagnostics |
| `robustness.py` | refits on alternative splits / initialisations / periods (`run_robustness`), summaries and figures |
| `comparison.py` | loads every method's saved metrics; leaders, heatmaps and figures across methods |

Tests: `python -m pytest tests` (synthetic data, a few seconds).
