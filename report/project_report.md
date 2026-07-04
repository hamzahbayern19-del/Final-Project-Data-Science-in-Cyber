# Final Project Report: Critical Evaluation of Network Intrusion Detection

**Course:** Data Science in Cyber — Dr. Uri Itai  
**Student:** Hamzah Hussein  
**Date:** June 2026

---

## Executive Summary

This project critically evaluates [kabure/Network-Intrusion-Detection-Using-Machine-Learning](https://github.com/kabure/Network-Intrusion-Detection-Using-Machine-Learning), which presents NSL-KDD experiments with **near-perfect accuracy** on several models.

**Stage 1 — Tutorial-style reproduction:** official train/test files, label-encoded categoricals, `RandomForestClassifier(n_estimators=100)` → **76.65% accuracy** on the held-out test partition.

**Stage 2 — Corrected evaluation:** attack-positive metrics, probability-based ROC-AUC/PR-AUC, model-specific preprocessing, repeated group-aware hold-outs, conflict-resolution strategies, validation-based thresholding, and prevalence projection with stated assumptions.

**Key findings:**
- Tutorial-style accuracy is **far below** the “99%+” impression many readers take from repository screenshots and README wording.
- Default normal-positive precision/recall **overstate** normal-traffic performance and **understate** missed-attack risk.
- Attack recall on the official test split is only **61.1%** despite **96.6%** attack precision — a dangerous trade-off for blue teams.
- NSL-KDD has **few duplicate connection patterns** (31 rows in repeated groups) compared with other cyber datasets; group-aware splits reduce optimism only slightly (F1 0.9990 vs 0.9994).
- Train/test **distribution shift** is severe: 46.5% attack rate in training vs **56.9%** in the official test set.
- Mann-Whitney test on zero-valued numeric features: **not significant** (p ≈ 0.26) — errors are not driven by sparse connections alone.
- At 1% attack prevalence in live traffic, projected precision ≈ **88%** (assuming fixed TPR/FPR from our group-aware model).

The reference repository describes exploratory notebooks and accuracy tables. It does **not** explicitly claim SOC-ready deployment; operational risk is our **interpretation**, not a direct author claim.

---

## 1. Summary of the Source

Binary and multiclass intrusion detection on the NSL-KDD benchmark using classical ML (Random Forest, SVM, etc.). The repository emphasizes high accuracy figures and visual comparisons across models, suggesting strong practical detection capability.

---

## 2. Critical Evaluation

### 2.1 Positive-class interpretation

NSL-KDD labels include `normal` and many attack types. Tutorials often report precision/recall with **normal** implicitly treated as the positive class when using accuracy-first framing.

| Metric | Tutorial framing (normal positive) | Corrected (attack positive) |
|--------|-------------------------------------:|----------------------------:|
| Precision | 0.654 | 0.966 |
| Recall | 0.972 | 0.611 |
| F1 | 0.782 | 0.749 |

High normal recall hides that **39% of attacks are missed** on the official test split.

### 2.2 ROC-AUC vs accuracy

Probability scores yield **ROC-AUC 0.964** and **PR-AUC 0.966** for attack detection — ranking quality is strong even when hard-label recall is modest. Accuracy alone is misleading under class shift.

### 2.3 Duplicate and conflicting labels

| Statistic | Value |
|-----------|------:|
| Duplicate occurrences | 16 |
| Rows in repeated groups | 31 |
| Conflicting patterns | 7 |
| Rows in conflicting patterns | 14 |

NSL-KDD is much cleaner than URL-phishing datasets, but conflicting connection signatures still exist and should be documented.

**Conflict-resolution strategies** (group-aware split, XGBoost):

| Strategy | Rows | F1 |
|----------|-----:|---:|
| keep_first | 125,957 | 0.999 |
| majority vote | 125,957 | 0.999 |
| drop_conflicts | 125,959 | 0.999 |

Impact is minimal here because duplicates are rare; methodology still matters for reproducibility.

### 2.4 Repeated group-aware evaluation (XGBoost F1)

| Method | F1 (range / mean) |
|--------|-------------------|
| Source random hold-out (5 seeds) | 0.999 – 0.999 |
| Group hold-out (5 seeds) | 0.999 – 0.999 |
| StratifiedGroupKFold (3 folds) | 0.999 ± 0.000 |

Within-training evaluation looks near-perfect because tree models memorize recurring connection signatures. **Official test evaluation** tells a different story.

### 2.5 Train/test distribution shift

The NSL-KDD authors designed a difficult test split with attack types not proportionally represented. Our training attack rate is **46.5%** while the official test set is **56.9%** attacks — benchmarks trained only on training-fold metrics will appear far more optimistic than deployment on the official test partition.

### 2.6 Deployment interpretation (not an explicit source claim)

High within-sample metrics do not imply unsupervised SOC deployment without prevalence calibration, drift monitoring, and attack-recall-focused thresholds.

---

## 3. Feature Engineering

- **One-hot pipeline vs tutorial label encoding (logistic regression):** proper one-hot + scaling reaches F1 **0.970** vs **0.876** with tutorial encoding — arbitrary ordinals hurt linear models.
- **Scaling ablation:** scaling improves logistic convergence and stability; tree models skip scaling.
- **Modern features not in dataset:** flow entropy, TLS fingerprints, JA3/JA4 hashes, DNS graph features, endpoint telemetry — required for contemporary intrusion detection.

---

## 4. Reproducibility

Tutorial-style Random Forest reproduction implemented (76.65% official-test accuracy). Dependencies pinned. Executed pipeline, notebook, and five automated tests cover duplicate summaries, group isolation, and metrics.

---

## 5. Experimental Results

### 5.1 Metric definitions

- **Accuracy** = (TP+TN) / N  
- **Precision** = TP / (TP+FP)  
- **Recall** = TP / (TP+FN)  
- **F1** = 2PR / (P+R)  
- **F₂** = 5PR / (4P+R) — weights recall higher, appropriate for intrusion detection  
- **MCC** = (TP·TN − FP·FN) / √((TP+FP)(TP+FN)(TN+FP)(TN+FN))  
- **ROC-AUC** — ranking quality across thresholds  
- **PR-AUC** — important under low prevalence  

### 5.2 Threshold methodology

1. Group-aware **train / validation / test** split on training file  
2. Select threshold on **validation** (max F₂) → **0.20**  
3. Evaluate **once** on test → F1 bootstrap mean **0.999** [0.999, 0.999]  
4. Test-set threshold sweep is **descriptive only**

### 5.3 Prevalence projection (assumes fixed TPR/FPR)

| Prevalence | Projected precision |
|------------|-------------------:|
| 1% | 0.883 |
| 5% | 0.975 |
| 10% | 0.988 |
| 46.5% (training) | 0.998 |

---

## 6. Error Analysis

### Mann-Whitney U test (zero-valued numeric features)

| Group | Mean zero-valued features |
|-------|-------------------------:|
| Correct | 26.55 |
| Incorrect | 26.58 |

U = 258829, **p = 0.259**, Cohen's d = **0.016** — misclassifications are not explained by sparse feature vectors alone.

Separate FP/FN/TN/TP profiles are in `results/error_profile_by_outcome.csv`.

---

## 7. Conclusions

1. Tutorial accuracy impression: **misleading** for binary attack detection on the official test split.  
2. Metric interpretation: **must use attack as positive class** and report recall explicitly.  
3. Duplicate leakage: **limited in NSL-KDD** but methodology is still required.  
4. Distribution shift: **major** between training and official test files.  
5. Operational value: requires validation thresholds, prevalence-aware interpretation, and recall-focused metrics.

**Recommendation:** Useful teaching benchmark and pipeline prototype yes; production NIDS replacement no.

---

## 8. Summing It Up

| Item | Answer |
|------|--------|
| Problem | Network intrusion detection (NSL-KDD) |
| Tutorial-style reproduction | 76.65% official-test accuracy |
| Corrected attack recall | 61.1% (official test, RF) |
| Group-aware XGBoost F1 (within train) | 0.999 ± 0.000 |
| Author “99% accuracy” impression supported on official test? | **No** |
| Production-ready (explicit claim)? | No — inferred only |
| Main insight | Accuracy on easy within-sample splits hides poor attack recall under distribution shift |
