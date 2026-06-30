"""Tests for duplicate handling, splits, and metrics."""

import numpy as np
import pandas as pd

from src.duplicates import duplicate_summary, resolve_conflicts
from src.evaluation import classification_metrics, precision_at_prevalence
from src.load_data import FEATURE_NAMES, load_nsl_kdd_train
from src.splits import group_aware_split


def test_duplicate_summary_keys():
    frame = load_nsl_kdd_train("data/KDDTrain+.txt")
    summary = duplicate_summary(frame)
    assert summary["total_rows"] == len(frame)
    assert summary["rows_in_repeated_groups"] >= summary["duplicate_occurrences"]


def test_group_split_isolation():
    frame = load_nsl_kdd_train("data/KDDTrain+.txt")
    x_train, x_test, _, _ = group_aware_split(frame, random_state=42)
    train_keys = x_train.astype(str).agg("|".join, axis=1)
    test_keys = x_test.astype(str).agg("|".join, axis=1)
    assert train_keys.isin(test_keys).sum() == 0


def test_drop_conflicts_reduces_rows():
    frame = load_nsl_kdd_train("data/KDDTrain+.txt")
    cleaned = resolve_conflicts(frame, "drop_conflicts")
    assert len(cleaned) < len(frame)


def test_precision_at_prevalence_bounds():
    value = precision_at_prevalence(recall=0.9, specificity=0.95, target_prevalence=0.01)
    assert 0.0 <= value <= 1.0


def test_classification_metrics_perfect():
    y = np.array([0, 1, 1, 0])
    metrics = classification_metrics(y, y)
    assert metrics["accuracy"] == 1.0
