"""Train/test splitting strategies including group-aware partitions."""

from typing import Tuple

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, train_test_split

from .duplicates import feature_pattern_key, feature_pattern_key_from_features
from .preprocessing import split_features_target


def source_split_from_train(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Match common tutorials: random hold-out from the training file only."""
    x, y = split_features_target(frame)
    return train_test_split(x, y, test_size=test_size, random_state=random_state)


def stratified_split(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified split preserving attack prevalence."""
    x, y = split_features_target(frame)
    return train_test_split(
        x, y, test_size=test_size, random_state=random_state, stratify=y
    )


def train_val_test_split(
    frame: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Group-aware 60/15/20 split for threshold selection on validation data."""
    x, y = split_features_target(frame)
    groups = feature_pattern_key(frame)
    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_val_idx, test_idx = next(gss_test.split(x, y, groups=groups))

    x_train_val, x_test = x.iloc[train_val_idx], x.iloc[test_idx]
    y_train_val, y_test = y.iloc[train_val_idx], y.iloc[test_idx]
    groups_tv = feature_pattern_key_from_features(x_train_val)

    relative_val = val_size / (1.0 - test_size)
    gss_val = GroupShuffleSplit(
        n_splits=1, test_size=relative_val, random_state=random_state + 1
    )
    train_idx, val_idx = next(gss_val.split(x_train_val, y_train_val, groups=groups_tv))

    return (
        x_train_val.iloc[train_idx],
        x_train_val.iloc[val_idx],
        x_test,
        y_train_val.iloc[train_idx],
        y_train_val.iloc[val_idx],
        y_test,
    )


def group_aware_split(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Ensure identical connection vectors stay in the same partition."""
    x, y = split_features_target(frame)
    groups = feature_pattern_key(frame)
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_idx, test_idx = next(splitter.split(x, y, groups=groups))
    return x.iloc[train_idx], x.iloc[test_idx], y.iloc[train_idx], y.iloc[test_idx]


def split_prevalence_report(
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.Series:
    """Compare class prevalence and mean zero-numeric counts across partitions."""
    from .load_data import NUMERIC_FEATURES

    train_zeros = (x_train[NUMERIC_FEATURES] == 0).sum(axis=1).mean()
    test_zeros = (x_test[NUMERIC_FEATURES] == 0).sum(axis=1).mean()
    return pd.Series(
        {
            "train_attack_rate": y_train.mean(),
            "test_attack_rate": y_test.mean(),
            "train_mean_zero_numeric": train_zeros,
            "test_mean_zero_numeric": test_zeros,
        }
    )
