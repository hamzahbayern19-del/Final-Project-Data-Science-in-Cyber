"""Model evaluation helpers with cybersecurity-oriented metrics."""

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .load_data import NUMERIC_FEATURES


def classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
    positive_label: int = 1,
) -> Dict[str, float]:
    """Compute classification metrics for a chosen positive class."""
    metrics: Dict[str, float] = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, pos_label=positive_label, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, pos_label=positive_label, zero_division=0
        ),
        "f1": f1_score(y_true, y_pred, pos_label=positive_label, zero_division=0),
        "f2": fbeta_score(
            y_true, y_pred, beta=2, pos_label=positive_label, zero_division=0
        ),
        "mcc": matthews_corrcoef(y_true, y_pred),
    }
    if y_proba is not None and len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        metrics["pr_auc"] = average_precision_score(y_true, y_proba)
    return metrics


def metrics_to_frame(results: Dict[str, Dict[str, float]]) -> pd.DataFrame:
    """Convert nested metric dict to a comparison DataFrame."""
    return pd.DataFrame(results).T.sort_values("f1", ascending=False)


def confusion_breakdown(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, int]:
    """Return TN, FP, FN, TP for binary attack detection."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def precision_at_prevalence(
    recall: float,
    specificity: float,
    target_prevalence: float,
) -> float:
    """Positive predictive value when deployment prevalence differs from training."""
    sensitivity = recall
    false_positive_rate = 1.0 - specificity
    numerator = sensitivity * target_prevalence
    denominator = numerator + false_positive_rate * (1.0 - target_prevalence)
    return numerator / denominator if denominator > 0 else 0.0


def threshold_analysis(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Sweep decision thresholds and report operational metrics."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.95, 19)

    rows = []
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        metrics = classification_metrics(y_true, y_pred, y_proba)
        rows.append(
            {
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "f2": metrics["f2"],
                **confusion_breakdown(y_true, y_pred),
            }
        )
    return pd.DataFrame(rows)


def error_profile(
    x_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Quantitative comparison of correct vs incorrect predictions."""
    analysis = x_test.copy()
    analysis["true_label"] = y_true
    analysis["pred_label"] = y_pred
    analysis["correct"] = analysis["true_label"] == analysis["pred_label"]
    analysis["zero_numeric_count"] = (analysis[NUMERIC_FEATURES] == 0).sum(axis=1)
    if y_proba is not None:
        analysis["confidence"] = y_proba

    return (
        analysis.groupby("correct")
        .agg(
            count=("correct", "size"),
            mean_zero_numeric=("zero_numeric_count", "mean"),
            std_zero_numeric=("zero_numeric_count", "std"),
        )
        .reset_index()
    )


def zero_numeric_significance_test(
    x_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, float]:
    """Mann-Whitney U test: zero-valued numeric features for correct vs incorrect."""
    zero_count = (x_test[NUMERIC_FEATURES] == 0).sum(axis=1).values
    correct = y_true == y_pred
    group_correct = zero_count[correct]
    group_incorrect = zero_count[~correct]
    statistic, p_value = stats.mannwhitneyu(
        group_incorrect, group_correct, alternative="greater"
    )
    pooled_std = np.sqrt(
        (group_correct.std(ddof=1) ** 2 + group_incorrect.std(ddof=1) ** 2) / 2
    )
    cohens_d = (
        (group_incorrect.mean() - group_correct.mean()) / pooled_std
        if pooled_std > 0
        else 0.0
    )
    diff = group_incorrect.mean() - group_correct.mean()
    se = np.sqrt(
        group_correct.var(ddof=1) / len(group_correct)
        + group_incorrect.var(ddof=1) / len(group_incorrect)
    )
    ci_low, ci_high = diff - 1.96 * se, diff + 1.96 * se
    return {
        "mean_zero_correct": float(group_correct.mean()),
        "mean_zero_incorrect": float(group_incorrect.mean()),
        "mannwhitney_u": float(statistic),
        "p_value": float(p_value),
        "cohens_d": float(cohens_d),
        "diff_ci_low": float(ci_low),
        "diff_ci_high": float(ci_high),
    }


def error_profile_by_outcome(
    x_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """Profile TN, FP, FN, TP separately."""
    analysis = x_test.copy()
    analysis["true_label"] = y_true
    analysis["pred_label"] = y_pred
    analysis["zero_numeric_count"] = (analysis[NUMERIC_FEATURES] == 0).sum(axis=1)
    if y_proba is not None:
        analysis["confidence"] = y_proba

    def outcome(row):
        if row.true_label == 1 and row.pred_label == 1:
            return "TP"
        if row.true_label == 0 and row.pred_label == 0:
            return "TN"
        if row.true_label == 0 and row.pred_label == 1:
            return "FP"
        return "FN"

    analysis["outcome"] = analysis.apply(outcome, axis=1)
    return (
        analysis.groupby("outcome")
        .agg(
            count=("outcome", "size"),
            mean_zero_numeric=("zero_numeric_count", "mean"),
            mean_confidence=("confidence", "mean"),
        )
        .reset_index()
    )


def select_threshold_on_validation(
    y_val: np.ndarray,
    y_proba_val: np.ndarray,
    objective: str = "f2",
) -> float:
    """Pick threshold on validation data only (not test)."""
    sweep = threshold_analysis(y_val, y_proba_val)
    return float(sweep.loc[sweep[objective].idxmax(), "threshold"])


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 200,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """Bootstrap 95% CI for a scalar metric."""
    rng = np.random.default_rng(random_state)
    scores = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(metric_fn(y_true[idx], y_pred[idx]))
    if not scores:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(scores)), float(np.percentile(scores, 2.5)), float(np.percentile(scores, 97.5))
