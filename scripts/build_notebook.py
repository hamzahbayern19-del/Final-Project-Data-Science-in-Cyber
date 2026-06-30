#!/usr/bin/env python3
"""Generate the full analysis notebook required for submission."""

import json
from pathlib import Path


def md(text: str):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text: str):
    return {
        "cell_type": "code",
        "metadata": {},
        "source": text,
        "outputs": [],
        "execution_count": None,
    }


cells = [
    md(
        "# Network Intrusion Detection — Critical Reproduction Study\n\n"
        "**Course:** Data Science in Cyber | **Source:** "
        "[kabure/Network-Intrusion-Detection-Using-Machine-Learning]"
        "(https://github.com/kabure/Network-Intrusion-Detection-Using-Machine-Learning)"
    ),
    code(
        "import sys\nfrom pathlib import Path\n\n"
        "import matplotlib.pyplot as plt\nimport numpy as np\nimport pandas as pd\n"
        "import seaborn as sns\nfrom scipy.stats import kendalltau, spearmanr\n"
        "from sklearn.feature_selection import mutual_info_classif\n\n"
        "PROJECT_ROOT = Path('..').resolve()\n"
        "sys.path.insert(0, str(PROJECT_ROOT))\n\n"
        "from src.duplicates import duplicate_summary, conflicting_patterns_table\n"
        "from src.evaluation import zero_numeric_significance_test, error_profile_by_outcome\n"
        "from src.experiments import (\n"
        "    reproduce_source_random_forest, run_split_comparison, categorical_encoding_ablation,\n"
        "    scaling_ablation, operational_analysis, repeated_group_aware_evaluation,\n"
        "    conflict_resolution_comparison, summarize_repeated_f1,\n"
        ")\n"
        "from src.load_data import (\n"
        "    FEATURE_NAMES, NUMERIC_FEATURES, load_nsl_kdd_train, load_nsl_kdd_test,\n"
        ")\n"
        "from src.splits import group_aware_split\n\n"
        "sns.set_theme(style='whitegrid')\n"
        "train = load_nsl_kdd_train(PROJECT_ROOT / 'data' / 'KDDTrain+.txt')\n"
        "test = load_nsl_kdd_test(PROJECT_ROOT / 'data' / 'KDDTest+.txt')\n"
        "print('Train shape:', train.shape, '| Test shape:', test.shape)\n"
        "train.head()"
    ),
    md("## 1. Data loading, inspection, and data quality"),
    code(
        "print('Attack rate (train):', train['is_attack'].mean().round(3))\n"
        "print('Attack rate (test):', test['is_attack'].mean().round(3))\n"
        "print('Missing values:', train[FEATURE_NAMES].isna().sum().sum())\n"
        "print('Duplicate feature rows:', train.duplicated(subset=FEATURE_NAMES).sum())"
    ),
    code(
        "profile = pd.DataFrame([{\n"
        "    'feature': c, 'n_unique': train[c].nunique(), 'dtype': str(train[c].dtype),\n"
        "} for c in FEATURE_NAMES]).sort_values('n_unique')\nprofile.head(12)"
    ),
    md(
        "**Distribution-shift note:** official NSL-KDD test partition has a different attack mix "
        "than training — within-train metrics can look far more optimistic than official-test evaluation."
    ),
    md("## 2. Exploratory Data Analysis"),
    code(
        "fig, ax = plt.subplots(figsize=(6,4))\n"
        "counts = train['is_attack'].map({0:'Normal',1:'Attack'}).value_counts()\n"
        "sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False, ax=ax)\n"
        "ax.set_title('Class balance (training set)')\nplt.tight_layout(); plt.show()"
    ),
    code(
        "top = train['label'].value_counts().head(10)\n"
        "fig, ax = plt.subplots(figsize=(10,4))\n"
        "sns.barplot(x=top.values, y=top.index, hue=top.index, legend=False, ax=ax)\n"
        "ax.set_title('Top connection labels')\nplt.tight_layout(); plt.show()"
    ),
    code(
        "corr_rows = []\n"
        "y = train['is_attack']\n"
        "for feat in NUMERIC_FEATURES:\n"
        "    x = train[feat]\n"
        "    corr_rows.append({'feature': feat, 'pearson': x.corr(y),\n"
        "        'spearman': spearmanr(x,y).statistic, 'kendall': kendalltau(x,y).statistic})\n"
        "corr_df = pd.DataFrame(corr_rows).sort_values('spearman', key=abs, ascending=False)\n"
        "corr_df.head(10)"
    ),
    code(
        "mi = mutual_info_classif(train[NUMERIC_FEATURES], train['is_attack'], random_state=42)\n"
        "pd.DataFrame({'feature': NUMERIC_FEATURES, 'mutual_info': mi}).sort_values('mutual_info', ascending=False).head(10)"
    ),
    md("## 3. Duplicate and conflicting-label analysis"),
    code("pd.Series(duplicate_summary(train)).to_frame('count')"),
    code("conflicting_patterns_table(train).head(10)"),
    md("## 4. Tutorial-style source reproduction"),
    code("pd.Series(reproduce_source_random_forest(train, test))"),
    md(
        "Reproduction: official train/test files, label-encoded categoricals, "
        "`RandomForestClassifier(n_estimators=100)`. Report attack-positive metrics explicitly."
    ),
    md("## 5. Split comparison with repeated group-aware evaluation"),
    code("holdout, cv = run_split_comparison(train)\nholdout.reset_index()"),
    code("summarize_repeated_f1(train)"),
    code("repeated_group_aware_evaluation(train)"),
    code("conflict_resolution_comparison(train)"),
    md("## 6. Feature engineering ablations"),
    code("categorical_encoding_ablation(train)"),
    code("scaling_ablation(train)"),
    md("## 7. Threshold selection (validation) and prevalence projection"),
    code("val_sweep, test_sweep, prevalence, meta = operational_analysis(train)\nmeta"),
    code("prevalence"),
    md("## 8. Error analysis with statistical test"),
    code(
        "from sklearn.ensemble import RandomForestClassifier\n"
        "from sklearn.pipeline import Pipeline\n"
        "from src.preprocessing import preprocessor_for_model\n\n"
        "x_tr, x_te, y_tr, y_te = group_aware_split(train)\n"
        "pipe = Pipeline([\n"
        "  ('prep', preprocessor_for_model('Random Forest')),\n"
        "  ('model', RandomForestClassifier(n_estimators=200,\n"
        "    class_weight='balanced_subsample', random_state=42, n_jobs=-1)),\n"
        "])\n"
        "pipe.fit(x_tr, y_tr)\n"
        "pred = pipe.predict(x_te); proba = pipe.predict_proba(x_te)[:,1]\n"
        "stats = pd.Series(zero_numeric_significance_test(x_te, y_te.values, pred))\n"
        "stats"
    ),
    code("error_profile_by_outcome(x_te, y_te.values, pred, proba)"),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "cells": cells,
}

out = Path(__file__).resolve().parents[1] / "notebooks" / "analysis.ipynb"
out.write_text(json.dumps(nb, indent=1))
print(f"Wrote {out}")
