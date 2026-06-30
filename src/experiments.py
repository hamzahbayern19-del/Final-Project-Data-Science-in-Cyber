"""Experiment runners: source reproduction and corrected evaluations."""

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .duplicates import feature_pattern_key_from_features, resolve_conflicts
from .evaluation import (
    bootstrap_metric_ci,
    classification_metrics,
    confusion_breakdown,
    metrics_to_frame,
    precision_at_prevalence,
    select_threshold_on_validation,
    threshold_analysis,
)
from .load_data import CATEGORICAL_FEATURES, FEATURE_NAMES, NUMERIC_FEATURES
from .preprocessing import preprocessor_for_model, split_features_target
from .splits import (
    group_aware_split,
    source_split_from_train,
    split_prevalence_report,
    stratified_split,
    train_val_test_split,
)

RANDOM_STATE = 42
GROUP_SEEDS = [11, 22, 33, 44, 55]
CV_FOLDS = 3
SPLIT_COMPARISON_MODELS = ("Logistic Regression", "Random Forest", "XGBoost")


def _label_encode_like_tutorial(
    train: pd.DataFrame, test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Reproduce a common tutorial flaw: fit encoders on train+test combined."""
    combined = pd.concat([train, test], ignore_index=True)
    encoded = combined.copy()
    for column in CATEGORICAL_FEATURES:
        encoder = LabelEncoder()
        encoded[column] = encoder.fit_transform(combined[column].astype(str))
    return encoded.iloc[: len(train)].copy(), encoded.iloc[len(train) :].copy()


def reproduce_source_random_forest(
    train: pd.DataFrame, test: pd.DataFrame
) -> Dict[str, float]:
    """
    Reproduce common NSL-KDD tutorials:
    official train/test files, label-encoded categoricals, RF(n=100).
    """
    train_enc, test_enc = _label_encode_like_tutorial(train, test)
    x_train = train_enc[FEATURE_NAMES]
    x_test = test_enc[FEATURE_NAMES]
    y_train = train_enc["is_attack"]
    y_test = test_enc["is_attack"]

    model = RandomForestClassifier(
        n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1
    )
    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]

    normal_positive = classification_metrics(
        1 - y_test.values, 1 - y_pred, 1 - y_proba, positive_label=1
    )
    attack_positive = classification_metrics(y_test, y_pred, y_proba)

    return {
        "source_accuracy": float((y_pred == y_test).mean()),
        "source_precision_normal_positive": normal_positive["precision"],
        "source_recall_normal_positive": normal_positive["recall"],
        "source_f1_normal_positive": normal_positive["f1"],
        "corrected_attack_precision": attack_positive["precision"],
        "corrected_attack_recall": attack_positive["recall"],
        "corrected_attack_f1": attack_positive["f1"],
        "corrected_attack_roc_auc": attack_positive.get("roc_auc", float("nan")),
        "corrected_attack_pr_auc": attack_positive.get("pr_auc", float("nan")),
    }


def _model_registry() -> Dict:
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=12, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight="balanced_subsample",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def _train_xgboost_holdout(x_train, x_test, y_train, y_test) -> Dict[str, float]:
    prep = preprocessor_for_model("XGBoost")
    pipe = Pipeline(
        [
            ("prep", prep),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)
    y_pred = pipe.predict(x_test)
    y_proba = pipe.predict_proba(x_test)[:, 1]
    return classification_metrics(y_test, y_pred, y_proba)


def repeated_group_aware_evaluation(frame: pd.DataFrame) -> pd.DataFrame:
    """Repeat group-aware hold-outs and StratifiedGroupKFold across seeds."""
    rows: List[Dict] = []

    for seed in GROUP_SEEDS:
        x_tr, x_te, y_tr, y_te = group_aware_split(frame, random_state=seed)
        metrics = _train_xgboost_holdout(x_tr, x_te, y_tr, y_te)
        prev = split_prevalence_report(x_tr, y_tr, x_te, y_te)
        rows.append(
            {
                "method": "group_holdout",
                "seed": seed,
                "f1": metrics["f1"],
                "recall": metrics["recall"],
                "precision": metrics["precision"],
                **prev.to_dict(),
            }
        )

    x_train, x_test, y_train, y_test = stratified_split(frame)
    groups = feature_pattern_key_from_features(x_train)
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    prep = preprocessor_for_model("XGBoost")
    pipe = Pipeline(
        [
            ("prep", prep),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    cv_scores = cross_validate(
        pipe, x_train, y_train, cv=cv, scoring=["f1", "recall", "precision"], groups=groups
    )
    rows.append(
        {
            "method": "stratified_group_cv",
            "seed": RANDOM_STATE,
            "f1": cv_scores["test_f1"].mean(),
            "f1_std": cv_scores["test_f1"].std(),
            "recall": cv_scores["test_recall"].mean(),
            "precision": cv_scores["test_precision"].mean(),
        }
    )

    for seed in GROUP_SEEDS:
        x_tr, x_te, y_tr, y_te = source_split_from_train(frame, random_state=seed)
        metrics = _train_xgboost_holdout(x_tr, x_te, y_tr, y_te)
        rows.append(
            {
                "method": "source_random_holdout",
                "seed": seed,
                "f1": metrics["f1"],
                "recall": metrics["recall"],
                "precision": metrics["precision"],
            }
        )

    return pd.DataFrame(rows)


def conflict_resolution_comparison(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare deduplication / conflict-resolution strategies."""
    rows = []
    for strategy in ("keep_first", "majority", "drop_conflicts"):
        cleaned = resolve_conflicts(frame, strategy)
        x_tr, x_te, y_tr, y_te = group_aware_split(cleaned)
        metrics = _train_xgboost_holdout(x_tr, x_te, y_tr, y_te)
        metrics["strategy"] = strategy
        metrics["rows_after_cleaning"] = len(cleaned)
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("strategy")


def evaluate_split(frame: pd.DataFrame, split_name: str, split_fn) -> Tuple[pd.DataFrame, pd.DataFrame]:
    x_train, x_test, y_train, y_test = split_fn(frame)
    holdout: Dict[str, Dict[str, float]] = {}
    cv_rows: List[Dict] = []
    groups = feature_pattern_key_from_features(x_train)
    cv = StratifiedGroupKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    registry = _model_registry()

    for name in SPLIT_COMPARISON_MODELS:
        estimator = registry[name]
        pipe = Pipeline([("prep", preprocessor_for_model(name)), ("model", estimator)])
        cv_scores = cross_validate(
            pipe, x_train, y_train, cv=cv, scoring=scoring, groups=groups, n_jobs=-1
        )
        for metric in scoring:
            cv_rows.append(
                {
                    "split": split_name,
                    "model": name,
                    "metric": metric,
                    "cv_mean": cv_scores[f"test_{metric}"].mean(),
                    "cv_std": cv_scores[f"test_{metric}"].std(),
                }
            )
        pipe.fit(x_train, y_train)
        y_pred = pipe.predict(x_test)
        y_proba = pipe.predict_proba(x_test)[:, 1]
        holdout[name] = classification_metrics(y_test, y_pred, y_proba)

    holdout_df = metrics_to_frame(holdout)
    holdout_df["split"] = split_name
    return holdout_df, pd.DataFrame(cv_rows)


def run_split_comparison(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    strategies = {
        "source_random": lambda f: source_split_from_train(f, random_state=RANDOM_STATE),
        "stratified": stratified_split,
        "deduplicated_keep_first": lambda f: stratified_split(
            resolve_conflicts(f, "keep_first")
        ),
        "deduplicated_drop_conflicts": lambda f: stratified_split(
            resolve_conflicts(f, "drop_conflicts")
        ),
        "group_aware": group_aware_split,
    }
    holdout_frames, cv_frames = [], []
    for name, fn in strategies.items():
        h, c = evaluate_split(frame, name, fn)
        holdout_frames.append(h)
        cv_frames.append(c)
    return pd.concat(holdout_frames), pd.concat(cv_frames)


def scaling_ablation(frame: pd.DataFrame) -> pd.DataFrame:
    from .preprocessing import build_preprocessor

    x_train, x_test, y_train, y_test = stratified_split(frame)
    rows = []
    for scale in (False, True):
        pipe = Pipeline(
            [
                ("prep", build_preprocessor(scale_numeric=scale)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
                    ),
                ),
            ]
        )
        pipe.fit(x_train, y_train)
        metrics = classification_metrics(
            y_test, pipe.predict(x_test), pipe.predict_proba(x_test)[:, 1]
        )
        metrics["scaled"] = scale
        rows.append(metrics)
    return pd.DataFrame(rows).set_index("scaled")


def categorical_encoding_ablation(frame: pd.DataFrame) -> pd.DataFrame:
    """Compare one-hot pipeline vs tutorial-style label encoding for logistic regression."""
    x_train, x_test, y_train, y_test = stratified_split(frame)

    pipe_onehot = Pipeline(
        [
            ("prep", preprocessor_for_model("Logistic Regression")),
            (
                "model",
                LogisticRegression(
                    max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
                ),
            ),
        ]
    )
    pipe_onehot.fit(x_train, y_train)
    onehot_metrics = classification_metrics(
        y_test, pipe_onehot.predict(x_test), pipe_onehot.predict_proba(x_test)[:, 1]
    )
    onehot_metrics["encoding"] = "onehot_pipeline"

    train_df = x_train.copy()
    train_df["is_attack"] = y_train.values
    test_df = x_test.copy()
    test_df["is_attack"] = y_test.values
    train_enc, test_enc = _label_encode_like_tutorial(train_df, test_df)
    x_tr = train_enc[FEATURE_NAMES]
    x_te = test_enc[FEATURE_NAMES]
    y_tr = train_enc["is_attack"]
    y_te = test_enc["is_attack"]
    lr = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    )
    lr.fit(x_tr, y_tr)
    label_metrics = classification_metrics(y_te, lr.predict(x_te), lr.predict_proba(x_te)[:, 1])
    label_metrics["encoding"] = "label_encode_tutorial"

    return pd.DataFrame([onehot_metrics, label_metrics]).set_index("encoding")


def operational_analysis(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
    """Train/val/test with threshold chosen on validation only."""
    x_train, x_val, x_test, y_train, y_val, y_test = train_val_test_split(frame)
    prep = preprocessor_for_model("XGBoost")
    pipe = Pipeline(
        [
            ("prep", prep),
            (
                "model",
                XGBClassifier(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    eval_metric="logloss",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)
    val_proba = pipe.predict_proba(x_val)[:, 1]
    test_proba = pipe.predict_proba(x_test)[:, 1]

    best_threshold = select_threshold_on_validation(y_val.values, val_proba, objective="f2")
    y_pred_test = (test_proba >= best_threshold).astype(int)

    val_sweep = threshold_analysis(y_val.values, val_proba)
    test_sweep = threshold_analysis(y_test.values, test_proba)

    holdout = classification_metrics(y_test, y_pred_test, test_proba)
    breakdown = confusion_breakdown(y_test.values, y_pred_test)
    specificity = breakdown["tn"] / (breakdown["tn"] + breakdown["fp"])

    prevalence_rows = []
    train_rate = frame["is_attack"].mean()
    for prev in [0.01, 0.05, 0.10, train_rate]:
        prevalence_rows.append(
            {
                "assumed_prevalence": prev,
                "adjusted_precision": precision_at_prevalence(
                    holdout["recall"], specificity, prev
                ),
            }
        )

    f1_mean, f1_lo, f1_hi = bootstrap_metric_ci(
        y_test.values,
        y_pred_test,
        lambda yt, yp: classification_metrics(yt, yp)["f1"],
    )
    meta = {
        "validation_selected_threshold": best_threshold,
        "test_f1_bootstrap_mean": f1_mean,
        "test_f1_ci_low": f1_lo,
        "test_f1_ci_high": f1_hi,
        "assumption": "TPR and FPR fixed when prevalence changes (Bayes projection)",
    }
    return val_sweep, test_sweep, pd.DataFrame(prevalence_rows), meta


def summarize_repeated_f1(frame: pd.DataFrame) -> pd.DataFrame:
    """Aggregate repeated hold-out F1 for random vs group-aware splits."""
    repeated = repeated_group_aware_evaluation(frame)
    rows = []
    for method, label in (
        ("source_random_holdout", "source_random"),
        ("group_holdout", "group_aware"),
    ):
        subset = repeated[repeated["method"] == method]["f1"]
        rows.append(
            {
                "split_type": label,
                "f1_mean": subset.mean(),
                "f1_std": subset.std(),
                "f1_min": subset.min(),
                "f1_max": subset.max(),
                "n_repeats": len(subset),
            }
        )
    cv_row = repeated[repeated["method"] == "stratified_group_cv"].iloc[0]
    rows.append(
        {
            "split_type": "stratified_group_cv",
            "f1_mean": cv_row["f1"],
            "f1_std": cv_row.get("f1_std", float("nan")),
            "f1_min": float("nan"),
            "f1_max": float("nan"),
            "n_repeats": 5,
        }
    )
    return pd.DataFrame(rows)
