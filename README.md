# Assignment 17.1 — Comparing Classifiers

Comparison of **k-Nearest Neighbors, Logistic Regression, Decision Tree, and SVM** classifiers
on the [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
(Portuguese banking institution, telephone marketing campaigns).

## Business Problem

Predict whether a client will subscribe to a term deposit (`y`) so the marketing team can
prioritize callers most likely to convert — reducing wasted calls and lifting campaign ROI
while preserving customer experience.

## Repository Layout

```
.
├── README.md                                  # this file
├── requirements.txt                           # pinned dependencies
├── data/
│   └── README.md                              # data sourcing notes
│   └── bank-additional-full.csv               # downloaded on first notebook run
└── notebooks/
    └── assignment_17_1_bank_marketing.ipynb   # main analysis
```

## How to Run

```powershell
# from the project root
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab notebooks/assignment_17_1_bank_marketing.ipynb
```

Run all cells. The notebook will download the dataset from UCI on first run and cache it under
`data/`.

## Summary of Findings

Full write-up: **[RESULTS.md](RESULTS.md)**. Headline metrics on the test set (n = 8,238):

| Model | Test Accuracy | Test ROC-AUC | Test F1 (positive class) |
|---|---:|---:|---:|
| Baseline (DummyClassifier) | 0.8874 | 0.5000 | 0.0000 |
| Logistic Regression (tuned) | 0.9014 | 0.8008 | 0.3333 |
| K-Nearest Neighbors (tuned) | 0.9028 | 0.7915 | 0.3504 |
| **Decision Tree (tuned)** ⭐ | **0.9002** | **0.8095** | **0.3773** |
| SVM Linear (tuned) | 0.9011 | 0.7985 | 0.3191 |

**Winner:** the tuned **Decision Tree** (`max_depth=8, min_samples_leaf=20`) — best Test ROC-AUC
(0.8095) and best positive-class F1 (0.3773). At its operating point it converts at ~63.5%
precision vs. the 11.3% base rate, a **~5.6× lift** on the bank's call list.

Key business levers identified:
- Counter-cyclical campaigning (negative `emp.var.rate` coefficient is the strongest single driver)
- Prefer cellular over telephone contact
- Concentrate volume in March, September, October, December
- Build a re-engagement track for customers with `poutcome = success`

## Notebook Link

[Open the analysis notebook](notebooks/assignment_17_1_bank_marketing.ipynb)
