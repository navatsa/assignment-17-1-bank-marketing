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

> _Populated after running the notebook — see the **Findings** section at the bottom of
> [notebooks/assignment_17_1_bank_marketing.ipynb](notebooks/assignment_17_1_bank_marketing.ipynb)._

Headline metrics on the test set (filled in by the notebook):

| Model | Test Accuracy | Test ROC-AUC | Test F1 (positive class) |
|---|---|---|---|
| Baseline (DummyClassifier) | — | — | — |
| Logistic Regression (tuned) | — | — | — |
| K-Nearest Neighbors (tuned) | — | — | — |
| Decision Tree (tuned)       | — | — | — |
| SVM (tuned)                 | — | — | — |

## Notebook Link

[Open the analysis notebook](notebooks/assignment_17_1_bank_marketing.ipynb)
