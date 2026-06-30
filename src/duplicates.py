"""Duplicate connection-pattern analysis and conflict-resolution strategies."""

from typing import Dict, Literal

import pandas as pd

from .load_data import FEATURE_NAMES, NUMERIC_FEATURES

ConflictStrategy = Literal["keep_first", "majority", "drop_conflicts"]


def feature_pattern_key(frame: pd.DataFrame) -> pd.Series:
    """Stable identifier for identical connection feature vectors."""
    return frame[FEATURE_NAMES].astype(str).agg("|".join, axis=1)


def feature_pattern_key_from_features(x: pd.DataFrame) -> pd.Series:
    """Group identifier when only the feature matrix is available."""
    return x.astype(str).agg("|".join, axis=1)


def _conflicting_keys(frame: pd.DataFrame) -> pd.Index:
    keys = feature_pattern_key(frame)
    variants = frame.groupby(keys)["is_attack"].nunique()
    return variants[variants > 1].index


def duplicate_summary(frame: pd.DataFrame) -> Dict[str, int]:
    """Summarize duplicate rows, repeated groups, and label conflicts."""
    keys = feature_pattern_key(frame)
    group_sizes = keys.value_counts()
    repeated_mask = keys.map(group_sizes) > 1
    conflicting = _conflicting_keys(frame)

    return {
        "total_rows": len(frame),
        "duplicate_occurrences": int(frame.duplicated(subset=FEATURE_NAMES).sum()),
        "unique_patterns": int(group_sizes.shape[0]),
        "repeated_patterns": int((group_sizes > 1).sum()),
        "rows_in_repeated_groups": int(repeated_mask.sum()),
        "conflicting_patterns": int(conflicting.shape[0]),
        "rows_in_conflicting_patterns": int(keys.isin(conflicting).sum()),
    }


def conflicting_patterns_table(frame: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """Return repeated patterns whose rows disagree on the attack label."""
    keys = feature_pattern_key(frame)
    grouped = frame.groupby(keys)["is_attack"].agg(["count", "nunique", "min", "max"])
    conflicts = grouped[grouped["nunique"] > 1].sort_values("count", ascending=False)
    return conflicts.rename(
        columns={
            "count": "rows",
            "nunique": "distinct_labels",
            "min": "min_label",
            "max": "max_label",
        }
    ).head(top_n)


def resolve_conflicts(frame: pd.DataFrame, strategy: ConflictStrategy) -> pd.DataFrame:
    """Apply a documented strategy for duplicate / conflicting connection patterns."""
    keys = feature_pattern_key(frame)
    conflicting = _conflicting_keys(frame)

    if strategy == "drop_conflicts":
        return frame.loc[~keys.isin(conflicting)].reset_index(drop=True)

    if strategy == "majority":
        rows = []
        for _, group in frame.groupby(keys, sort=False):
            label = int(group["is_attack"].mode().iloc[0])
            row = group.iloc[0].copy()
            row["is_attack"] = label
            row[TARGET_NAME] = "normal" if label == 0 else row[TARGET_NAME]
            rows.append(row)
        return pd.DataFrame(rows).reset_index(drop=True)

    return frame.drop_duplicates(subset=FEATURE_NAMES, keep="first").reset_index(drop=True)


from .load_data import TARGET_NAME  # noqa: E402  — used in resolve_conflicts
