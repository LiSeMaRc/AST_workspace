# AST_workspace
Applied Statistical Learning Project. Prediction of bilateral trade flows with gravity variables.


## Set up for each contributor
git clone <repo>
cd AST_workspace
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
copy .env.example .env      # then edit WORKSPACE_DATA_DIR to point to your own folder
