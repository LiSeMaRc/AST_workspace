import pandas as pd
import numpy as np
from typing import List
from sklearn.model_selection import GroupShuffleSplit
from .data import impute_median
from .utils import save_latex_table


class TrainTestSplit :
    def __init__(self, data: pd.DataFrame, n=-1, seed=None, median_cols=None):          
        # Initialization of default values
        if seed is None :
            seed = np.random.SeedSequence().entropy
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        nb_countries = len(data["iso3_d"].unique())
        if n == -1 :
            n = nb_countries//10
        self.n = n

        # Actual train test split
        countries_list = data["iso3_d"].unique()
        test_countries = self.rng.choice(countries_list, size = self.n, replace = False)

        destination_test = data["iso3_d"].isin(test_countries)
        origin_test = data["iso3_o"].isin(test_countries)

        self.train_mask = ~(destination_test | origin_test)
        self.test_B_mask = destination_test ^ origin_test
        self.test_C_mask = destination_test & origin_test


        self.data = data
        self.median_cols = median_cols or []

        # Medians learned on the training set only
        self.train_data, self.medians = impute_median(self.data[self.train_mask], self.median_cols)
        self.test_B_data = None
        self.test_C_data = None

    def train(self):
        if self.train_data is None:
            self.train_data = self.data[self.train_mask]
        return self.train_data

    def _test(self, mask):
        df, _ = impute_median(self.data[mask], self.median_cols, self.medians)  # training medians
        return df

    def test_B(self):
        if self.test_B_data is None:
            self.test_B_data = self._test(self.test_B_mask)
        return self.test_B_data

    def test_C(self):
        if self.test_C_data is None:
            self.test_C_data = self._test(self.test_C_mask)
        return self.test_C_data

    def train_test_split(self, features : List[str], target : str = "tradeflow_baci", split_type = "B"):
        train_df = self.train()
        X_train = train_df[features]
        y_train = train_df[target]
        if split_type == "B":
            test_df = self.test_B()
        elif split_type == "C":
            test_df = self.test_C()
        else : 
            raise InvalidSplitType
        X_test = test_df[features]
        y_test = test_df[target]
        return X_train,X_test,y_train,y_test 

    @classmethod
    def train_test_split_A(cls, data, features, target="tradeflow_baci",
                           test_size=0.2, seed=None, columns_to_impute = None):
        # Unordered pair id: X_ij and X_ji get the same id,
        # so both directions of a pair end up in the same set
        o, d = data["iso3_o"], data["iso3_d"]
        pair_id = np.where(o < d, o + "_" + d, d + "_" + o)

        # One random split in which each pair is entirely in train or entirely in test
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(data, groups=pair_id))

        train_df = data.iloc[train_idx]
        columns_to_impute = columns_to_impute or []
        train_df, medians = impute_median(train_df, columns_to_impute)
        test_df = data.iloc[test_idx]
        test_df, _ = impute_median(test_df, columns_to_impute, medians)
        return train_df[features], test_df[features], train_df[target], test_df[target]

class InvalidSplitType(Exception):
    pass

class InvalidImputeType(Exception):
    pass

    
class DuplicateImputeType(Exception):
    pass



def make_splits(data: pd.DataFrame, cols: list[str], target: str, median_cols: list[str],
                seed: int, n: int = -1, test_size: float = 0.2
                ) -> dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]:
    """Build the train / test sets of designs A, B and C for one seed.

    Parameters
    ----------
    data : pd.DataFrame
        Full dataset of directed pairs.
    cols : list[str]
        Columns kept in X (features, FE dummies, country codes).
    target : str
        Name of the target column.
    median_cols : list[str]
        Columns imputed with training medians.
    seed : int
        Random seed for the pair split (A) and the country draw (B, C).
    n : int, default -1
        Number of held-out countries in B and C (-1: 10% of countries).
    test_size : float, default 0.2
        Share of unordered pairs held out in design A.

    Returns
    -------
    splits : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        For each design "A", "B", "C": (X_train, X_test, y_train, y_test).
    """
    ts = TrainTestSplit(data, n=n, seed=seed, median_cols=median_cols)
    return {
        "A": TrainTestSplit.train_test_split_A(data, cols, target, test_size=test_size,
                                               seed=seed, columns_to_impute=median_cols),
        "B": ts.train_test_split(cols, target, split_type="B"),
        "C": ts.train_test_split(cols, target, split_type="C"),
    }


def summarise_splits(splits: dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]],
                     total_trade: float, subfolder: str | None = None,
                     seed: int | None = None, save: bool = False) -> pd.DataFrame:
    """Size, share of zeros and share of world trade of each train/test set.

    Parameters
    ----------
    splits : dict[str, tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]]
        Design -> (X_train, X_test, y_train, y_test), as returned by make_splits.
    total_trade : float
        Total world trade, used to compute each set's share.
    subfolder : str, optional
        Output subfolder for the saved table.
    seed : int, optional
        Seed of the split, used in the saved table's name and caption.
    save : bool, default False
        Whether to save the summary as a LaTeX table.

    Returns
    -------
    summary : pd.DataFrame
        One row per (design, set) with n_pairs, share_zero and share_trade.
    """
    summary = pd.DataFrame(
        [{"design": k, "set": s, "n_pairs": len(y),
          "share_zero": (y == 0).mean(), "share_trade": y.sum() / total_trade}
         for k, (_, _, y_tr, y_te) in splits.items()
         for s, y in [("train", y_tr), ("test", y_te)]]
    ).round(3)
    if save:
        save_latex_table(summary, name=f"split_summary_{seed}",
                         caption=f"Size, share of zeros and share of world trade of each set (seed {seed}).",
                         subfolder=subfolder, label=f"tab:split_summary_{seed}",
                         index=False, print_code=False)
    return summary


def design_folds(
    X: pd.DataFrame, 
    design: str, 
    n_folds: int = 5,
    seed: int | None = None
    ) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cross-validation folds inside a training set, built like the test split of each design.

    Parameters
    ----------
    X : pd.DataFrame
        Training data with columns "iso3_o" and "iso3_d".
    design : str
        "A": folds of unordered pairs (both directions in the same fold).
        "B" or "C": folds of countries; validation = pairs involving a held-out country,
        train = pairs involving none.
    n_folds : int, default 5
        Number of folds.
    seed : int, optional
        Random seed for the assignment of pairs or countries to folds.

    Returns
    -------
    folds : list[tuple[np.ndarray, np.ndarray]]
        (train, validation) row positions for each fold, usable as `cv=` in scikit-learn.

    Notes
    -----
    TODO: medians are imputed on the whole training set before CV, so validation folds
    slightly leak into the imputation. Not corrected for now.
    """
    # Unordered pair for design A
    o, d = X["iso3_o"], X["iso3_d"]
    pair = pd.Series(np.where(o < d, o + "_" + d, d + "_" + o), index=X.index)
    units = pair.unique() if design == "A" else o.unique()

    # Shuffle the units, cut them into n_folds disjoint groups, hold out one group per fold
    folds = []
    for group in np.array_split(np.random.default_rng(seed).permutation(units), n_folds):
        val = (pair.isin(group) if design == "A" else o.isin(group) | d.isin(group)).values
        folds.append((np.where(~val)[0], np.where(val)[0]))
    return folds