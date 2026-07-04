# Data Science in Cyber — Final Project

Critical reproduction and evaluation of **network intrusion detection** using the NSL-KDD dataset.

## Selected Source

| Item | Link |
|------|------|
| **Article / tutorial** | [Network Intrusion Detection Using Machine Learning (GitHub)](https://github.com/kabure/Network-Intrusion-Detection-Using-Machine-Learning) |
| **Original paper** | Tavallaee et al. (2009), *A detailed analysis of the KDD CUP 99 data set*, IEEE CISDA |
| **Original dataset** | [NSL-KDD (UNB)](https://www.unb.ca/cic/datasets/nsl.html) |
| **Reference implementation** | [kabure/Network-Intrusion-Detection-Using-Machine-Learning](https://github.com/kabure/Network-Intrusion-Detection-Using-Machine-Learning) |

The reference project trains Random Forest and related models on NSL-KDD and reports **very high accuracy**, implying strong intrusion-detection performance.

## Problem

Classify network connections as **attack** or **normal** using 41 connection-level features (protocol, service, flag, traffic statistics). False negatives (missed attacks) allow adversaries to persist; false positives flood security analysts with alerts.

## Repository Structure

```
cyber_final/
├── data/KDDTrain+.txt              # NSL-KDD training partition
├── data/KDDTest+.txt               # NSL-KDD test partition
├── notebooks/analysis.ipynb        # Main executable notebook
├── src/                            # Reusable modules
├── results/                        # Figures and metric tables
├── report/project_report.md        # Full written report (export to PDF)
├── run_analysis.py                 # Pipeline script
├── requirements.txt
└── README.md
```

## Setup

```bash
cd cyber_final
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Execution

```bash
pip install -r requirements.txt
python3 run_analysis.py
jupyter notebook notebooks/analysis.ipynb
pytest
```

The written report is at `report/project_report.md` (export to PDF for submission).

## Dataset

- **Source:** NSL-KDD — refined KDD Cup 99 intrusion detection benchmark
- **Training size:** 125,973 labeled connections
- **Test size:** 22,544 labeled connections
- **Features:** 38 numeric traffic statistics + 3 categorical fields (`protocol_type`, `service`, `flag`)
- **Target:** binary `is_attack` (1 = any attack type, 0 = normal)

## Author

Individual course project — Data Science in Cyber, University of Haifa.

**Student:** Hamzah Hussein  
**Submission deadline:** Friday, July 10, 2026, 23:59.
