#!/usr/bin/env python3
"""Run full network intrusion detection pipeline and save artifacts for the report."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import kendalltau, spearmanr
from sklearn.feature_selection import mutual_info_classif

from src.duplicates import conflicting_patterns_table, duplicate_summary
from src.evaluation import (
    error_profile,
    error_profile_by_outcome,
    zero_numeric_significance_test,
)
from src.experiments import (
    categorical_encoding_ablation,
    conflict_resolution_comparison,
    operational_analysis,
    reproduce_source_random_forest,
    repeated_group_aware_evaluation,
    run_split_comparison,
    scaling_ablation,
    summarize_repeated_f1,
)
from src.load_data import (
    CATEGORICAL_FEATURES,
    FEATURE_NAMES,
    NUMERIC_FEATURES,
    load_nsl_kdd_combined,
    load_nsl_kdd_test,
    load_nsl_kdd_train,
)
from src.preprocessing import split_features_target
from src.splits import group_aware_split

RANDOM_STATE = 42
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_TRAIN = PROJECT_ROOT / "data" / "KDDTrain+.txt"
DATA_TEST = PROJECT_ROOT / "data" / "KDDTest+.txt"
RESULTS_DIR = PROJECT_ROOT / "results"


def save_class_balance(frame: pd.DataFrame) -> None:
    counts = frame["is_attack"].value_counts().rename({0: "Normal", 1: "Attack"})
    fig, ax = plt.subplots(figsize=(6, 4))
    counts.plot(kind="bar", color=["#3498db", "#e67e22"], ax=ax)
    ax.set_title("Class Distribution (NSL-KDD Training Set)")
    ax.set_ylabel("Count")
    ax.set_xlabel("Class")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "class_balance.png", dpi=150)
    plt.close(fig)


def save_attack_type_distribution(frame: pd.DataFrame) -> None:
    top = frame["label"].value_counts().head(12)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(x=top.values, y=top.index, palette="rocket", ax=ax)
    ax.set_title("Top connection labels in NSL-KDD training data")
    ax.set_xlabel("Count")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "attack_type_distribution.png", dpi=150)
    plt.close(fig)


def save_numeric_distributions(frame: pd.DataFrame) -> None:
    sample_features = NUMERIC_FEATURES[:6]
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, feature in zip(axes.ravel(), sample_features):
        sns.histplot(
            data=frame,
            x=feature,
            hue="is_attack",
            bins=30,
            element="step",
            ax=ax,
        )
        ax.set_title(feature, fontsize=9)
    plt.suptitle("Numeric connection features by class (sample)")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "numeric_distributions.png", dpi=120)
    plt.close(fig)


def correlation_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    y = frame["is_attack"]
    for feature in NUMERIC_FEATURES:
        x = frame[feature]
        rows.append(
            {
                "feature": feature,
                "pearson": x.corr(y, method="pearson"),
                "spearman": spearmanr(x, y).statistic,
                "kendall": kendalltau(x, y).statistic,
            }
        )
    corr_df = pd.DataFrame(rows).sort_values("spearman", key=abs, ascending=False)
    corr_df.to_csv(RESULTS_DIR / "correlation_with_target.csv", index=False)

    top = corr_df.head(12)
    fig, ax = plt.subplots(figsize=(10, 6))
    x_pos = np.arange(len(top))
    width = 0.25
    ax.bar(x_pos - width, top["pearson"], width, label="Pearson")
    ax.bar(x_pos, top["spearman"], width, label="Spearman")
    ax.bar(x_pos + width, top["kendall"], width, label="Kendall")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(top["feature"], rotation=45, ha="right")
    ax.set_title("Correlation with attack label (top 12 numeric features)")
    ax.legend()
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "correlation_top_features.png", dpi=150)
    plt.close(fig)
    return corr_df


def redundancy_analysis(frame: pd.DataFrame) -> pd.DataFrame:
    corr = frame[NUMERIC_FEATURES].corr(method="spearman")
    pairs = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            value = corr.iloc[i, j]
            if abs(value) >= 0.85:
                pairs.append({"feature_a": cols[i], "feature_b": cols[j], "spearman_r": value})
    pair_df = pd.DataFrame(pairs).sort_values("spearman_r", key=abs, ascending=False)
    pair_df.to_csv(RESULTS_DIR / "redundant_feature_pairs.csv", index=False)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Spearman correlation matrix (numeric features)")
    plt.tight_layout()
    fig.savefig(RESULTS_DIR / "correlation_heatmap.png", dpi=120)
    plt.close(fig)
    return pair_df


def column_profile(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for feature in FEATURE_NAMES:
        values = frame[feature]
        rows.append(
            {
                "feature": feature,
                "n_unique": values.nunique(),
                "dtype": str(values.dtype),
            }
        )
    profile = pd.DataFrame(rows)
    profile.to_csv(RESULTS_DIR / "column_profile.csv", index=False)
    return profile


def mutual_information(frame: pd.DataFrame) -> pd.DataFrame:
    x_numeric = frame[NUMERIC_FEATURES]
    mi = mutual_info_classif(x_numeric, frame["is_attack"], random_state=RANDOM_STATE)
    mi_df = pd.DataFrame({"feature": NUMERIC_FEATURES, "mutual_info": mi}).sort_values(
        "mutual_info", ascending=False
    )
    mi_df.to_csv(RESULTS_DIR / "mutual_information.csv", index=False)
    return mi_df


def save_error_analysis(frame: pd.DataFrame) -> None:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.pipeline import Pipeline

    from src.preprocessing import preprocessor_for_model

    x_train, x_test, y_train, y_test = group_aware_split(frame)
    pipe = Pipeline(
        [
            ("prep", preprocessor_for_model("Random Forest")),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    pipe.fit(x_train, y_train)
    y_pred = pipe.predict(x_test)
    y_proba = pipe.predict_proba(x_test)[:, 1]

    profile = error_profile(x_test, y_test.values, y_pred, y_proba)
    profile.to_csv(RESULTS_DIR / "error_profile.csv", index=False)

    by_outcome = error_profile_by_outcome(x_test, y_test.values, y_pred, y_proba)
    by_outcome.to_csv(RESULTS_DIR / "error_profile_by_outcome.csv", index=False)

    sig = zero_numeric_significance_test(x_test, y_test.values, y_pred)
    pd.Series(sig).to_csv(RESULTS_DIR / "zero_numeric_significance.csv")

    analysis = x_test.copy()
    analysis["true_label"] = y_test.values
    analysis["pred_label"] = y_pred
    analysis["zero_numeric_count"] = (analysis[NUMERIC_FEATURES] == 0).sum(axis=1)
    fp = analysis[(analysis["true_label"] == 0) & (analysis["pred_label"] == 1)].copy()
    fn = analysis[(analysis["true_label"] == 1) & (analysis["pred_label"] == 0)].copy()
    fp["error_type"] = "false_positive"
    fn["error_type"] = "false_negative"
    pd.concat([fp, fn]).head(20).to_csv(RESULTS_DIR / "error_examples.csv", index=False)


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    train = load_nsl_kdd_train(DATA_TRAIN)
    test = load_nsl_kdd_test(DATA_TEST)
    combined = load_nsl_kdd_combined(DATA_TRAIN, DATA_TEST)

    dup = duplicate_summary(train)
    pd.Series(dup).to_csv(RESULTS_DIR / "duplicate_summary.csv")
    conflicting_patterns_table(train).to_csv(RESULTS_DIR / "conflicting_patterns.csv")

    summary = {
        **dup,
        "attack_rate_train": train["is_attack"].mean(),
        "attack_rate_test": test["is_attack"].mean(),
        "missing_values": int(train[FEATURE_NAMES].isna().sum().sum()),
        "n_services": train["service"].nunique(),
        "n_protocols": train["protocol_type"].nunique(),
    }
    pd.Series(summary).to_csv(RESULTS_DIR / "data_summary.csv")

    save_class_balance(train)
    save_attack_type_distribution(train)
    save_numeric_distributions(train)
    correlation_analysis(train)
    redundancy_analysis(train)
    column_profile(train)
    mutual_information(train)

    source_metrics = reproduce_source_random_forest(train, test)
    pd.Series(source_metrics).to_csv(RESULTS_DIR / "source_reproduction.csv")
    print("Source reproduction:", source_metrics)

    holdout_all, cv_all = run_split_comparison(train)
    holdout_all.to_csv(RESULTS_DIR / "split_comparison_holdout.csv")
    cv_all.to_csv(RESULTS_DIR / "split_comparison_cv.csv")

    categorical_encoding_ablation(train).to_csv(RESULTS_DIR / "encoding_ablation.csv")
    scaling_ablation(train).to_csv(RESULTS_DIR / "scaling_ablation.csv")

    repeated_group_aware_evaluation(train).to_csv(
        RESULTS_DIR / "repeated_group_evaluation.csv", index=False
    )
    conflict_resolution_comparison(train).to_csv(
        RESULTS_DIR / "conflict_resolution_comparison.csv"
    )

    val_sweep, test_sweep, prevalence, op_meta = operational_analysis(train)
    val_sweep.to_csv(RESULTS_DIR / "threshold_analysis_validation.csv", index=False)
    test_sweep.to_csv(RESULTS_DIR / "threshold_analysis_test_descriptive.csv", index=False)
    prevalence.to_csv(RESULTS_DIR / "prevalence_precision.csv", index=False)
    pd.Series(op_meta).to_csv(RESULTS_DIR / "operational_threshold_meta.csv")
    summarize_repeated_f1(train).to_csv(RESULTS_DIR / "repeated_f1_summary.csv", index=False)

    save_error_analysis(train)

    best = holdout_all.reset_index().query("split == 'group_aware'").sort_values(
        "f1", ascending=False
    )
    print("\nGroup-aware holdout (top models):")
    print(best.head(5).to_string(index=False))
    print(f"\nArtifacts saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
