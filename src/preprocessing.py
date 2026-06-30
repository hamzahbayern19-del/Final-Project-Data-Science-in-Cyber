"""Feature preprocessing for network intrusion classification."""

from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .load_data import CATEGORICAL_FEATURES, FEATURE_NAMES, NUMERIC_FEATURES


def split_features_target(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix X and binary target y (1 = attack)."""
    x = frame[FEATURE_NAMES].copy()
    y = frame["is_attack"].copy()
    return x, y


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Encode categoricals and optionally scale numeric connection statistics."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(steps=numeric_steps), NUMERIC_FEATURES),
            ("categorical", categorical, CATEGORICAL_FEATURES),
        ]
    )


def preprocessor_for_model(model_name: str, scale_numeric: bool = True) -> ColumnTransformer:
    """Model-specific preprocessing: tree models skip scaling by default."""
    if model_name in {"Random Forest", "Decision Tree", "Gradient Boosting", "XGBoost"}:
        return build_preprocessor(scale_numeric=False)
    return build_preprocessor(scale_numeric=scale_numeric)


def train_test_split_data(
    frame: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split preserving attack prevalence."""
    x, y = split_features_target(frame)
    return train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
