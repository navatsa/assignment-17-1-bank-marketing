# Assignment 17.1 — Results & Outcomes

End-to-end run of [notebooks/assignment_17_1_bank_marketing.ipynb](notebooks/assignment_17_1_bank_marketing.ipynb)
against the UCI Bank Marketing dataset (41,188 rows × 21 columns).

Run date: 2026-06-23
Environment: Python 3.14.3 (conda), scikit-learn 1.8.0, pandas 3.0.2

---

## 1. Dataset Snapshot

| Property | Value |
|---|---|
| Rows | 41,188 |
| Columns (raw) | 21 |
| Features used (after dropping `duration`) | 19 |
| Numeric features | 9 |
| Categorical features | 10 |
| Missing values | 0 |
| `"unknown"` categorical cells | 12,718 (kept as their own category) |
| Target balance | 88.73% `no` / 11.27% `yes` |
| Train / Test split | 32,950 / 8,238 (stratified, 80/20, `random_state=42`) |

The target is **moderately imbalanced** — only ~11% of contacts subscribed — so we use **ROC-AUC** and **F1 on the positive class** as our primary metrics rather than raw accuracy.

---

## 2. Baseline (`DummyClassifier`, strategy = `most_frequent`)

| Metric | Value |
|---|---|
| Test Accuracy | **0.8874** |
| Test ROC-AUC | **0.5000** |
| Test F1 (positive class) | **0.0000** |

Always predicting `no` already hits **88.7% accuracy** — proving why accuracy alone is misleading on this dataset. ROC-AUC = 0.5 confirms the baseline has zero discriminative power.

---

## 3. Default-Configuration Models

| Model | Train Time (s) | Train Acc | Test Acc | Test ROC-AUC |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.47 | 0.8999 | 0.9009 | **0.8008** |
| KNN | 0.10 | 0.9122 | 0.8969 | 0.7440 |
| Decision Tree | 0.38 | **0.9954** | 0.8418 | 0.6258 |
| SVM (RBF, `probability=True`) | **37,279.17** ⚠️ | 0.9050 | 0.9035 | 0.7060 |

**Observations:**
- **Logistic Regression** wins the default round (AUC 0.8008) — the bank-marketing signal is largely linear once features are standardized and categoricals are one-hot encoded.
- **Decision Tree at default depth massively overfits** — 99.5% train vs 84.2% test, AUC plunges to 0.626.
- **KNN** is fast to fit but has weak ranking (AUC 0.74).
- **Default RBF SVM is impractical at scale** — it took ~10.4 hours on 33k rows because `probability=True` requires an internal 5-fold CV recalibration. For tuning, we substitute LinearSVC (next section).

---

## 4. Hyperparameter Tuning (`GridSearchCV`, stratified 5-fold CV, scoring=`roc_auc`)

> **Note on SVM substitution:** A full RBF-kernel grid would have taken hundreds of hours. We tune a `LinearSVC` wrapped in `CalibratedClassifierCV` instead — same SVM family, calibrated probabilities, runs in seconds.

| Model | CV ROC-AUC (best) | Test ROC-AUC | Test Accuracy | Test F1 (pos) | Search Time (s) | Best Params |
|---|---:|---:|---:|---:|---:|---|
| **Decision Tree** ⭐ | 0.7855 | **0.8095** | 0.9002 | **0.3773** | 14.9 | `criterion='gini'`, `max_depth=8`, `min_samples_leaf=20` |
| Logistic Regression | 0.7896 | 0.8008 | 0.9014 | 0.3333 | 27.8 | `C=0.1`, `penalty='l1'` |
| SVM (Linear) | 0.7866 | 0.7985 | 0.9011 | 0.3191 | 4.6 | `C=0.01` |
| KNN | 0.7732 | 0.7915 | 0.9028 | 0.3504 | 24.6 | `n_neighbors=51`, `weights='uniform'` |

### Default vs Tuned ROC-AUC Gain

| Model | Default AUC | Tuned AUC | Δ AUC |
|---|---:|---:|---:|
| Logistic Regression | 0.8008 | 0.8008 | +0.0000 |
| KNN | 0.7440 | 0.7915 | **+0.0475** |
| Decision Tree | 0.6258 | 0.8095 | **+0.1837** |
| SVM | 0.7060 (RBF default) | 0.7985 (Linear tuned) | +0.0925 |

**Headline:** Tuning **rescued the Decision Tree** (+18 AUC points) and lifted KNN noticeably. Logistic Regression was already near its ceiling on default settings.

---

## 5. Best Model — Decision Tree (tuned)

**Best parameters:** `criterion='gini'`, `max_depth=8`, `min_samples_leaf=20`

### Classification Report (test set, n = 8,238)

```
              precision    recall  f1-score   support
          no     0.9135    0.9804    0.9458      7310
         yes     0.6352    0.2683    0.3773       928
    accuracy                         0.9002      8238
   macro avg     0.7743    0.6244    0.6615      8238
weighted avg     0.8821    0.9002    0.8817      8238
```

### Confusion Matrix

|  | Predicted `no` | Predicted `yes` |
|---|---:|---:|
| Actual `no` (7,310) | 7,167 ✅ | 143 |
| Actual `yes` (928) | 679 | 249 ✅ |

### Reading the numbers like a business owner
- **When the model predicts `yes`, it is right 63.5% of the time** (precision) — meaning roughly **2 out of 3 calls** flagged as high-propensity actually subscribe. Compared to the 11% baseline conversion rate, that's a **~5.6× lift**.
- **But the model only catches 26.8% of all true subscribers** at the default 0.5 threshold (recall) — it misses the rest. Lowering the threshold trades precision for recall and lets you scale outreach.
- **ROC-AUC = 0.81** says the model ranks subscribers above non-subscribers very well overall — so threshold tuning (next-steps item #1) is the right lever for production deployment.

---

## 6. Top 15 Drivers of Subscription (Logistic Regression coefficients)

| Direction | Feature | Plain-English Interpretation |
|---|---|---|
| ⬇ negative | `emp.var.rate` | Strong economy / rising employment → fewer subscriptions |
| ⬆ positive | `month_mar` | March campaigns convert above average |
| ⬆ positive | `cons.price.idx` | Higher consumer-price index correlates with subscription |
| ⬇ negative | `contact_telephone` | Landline contacts convert worse than cellular |
| ⬇ negative | `month_may` | May campaigns underperform (high volume / low yield) |
| ⬇ negative | `poutcome_failure` | Previous-campaign failures predict future failures |
| ⬇ negative | `month_nov`, `month_jun` | These months also underperform |
| ⬇ negative | `pdays` | Longer time since last contact reduces conversion |
| ⬆ positive | `job_retired` | Retirees are a high-conversion segment |
| ⬇ negative | `default_unknown`, `day_of_week_mon` | Mild negative effects |
| ⬆ positive | `cons.conf.idx` | Higher consumer confidence helps |
| ⬇ negative | `campaign`, `job_blue_collar` | More prior contacts → fatigue; blue-collar workers convert less |

(See chart 5 in the notebook for the visualization.)

---

## 7. Findings — For a Non-Technical Audience

1. **All four real models beat the always-say-no baseline on ROC-AUC** (0.79–0.81 vs 0.50). The customer attributes carry genuine, actionable signal.
2. **The strongest negative driver is the macro-economic indicator `emp.var.rate`.** When the economy is strong (rising employment), people prefer competing investments over term deposits — campaigns should scale **counter-cyclically**.
3. **Channel matters.** `contact = cellular` outperforms landline by ~10 percentage points — enrich contact lists with mobile numbers wherever possible.
4. **Season matters.** March, December, September and October each convert at **~45–50%** vs the 11% baseline. These are small-volume months today — they are **under-utilized opportunities**.
5. **Past success predicts future success.** Customers whose previous campaign succeeded (`poutcome = success`) convert at ~65%, six times the average. A **re-engagement track for past subscribers is the highest-ROI quick win**.
6. **Audience matters.** Students (~31% conversion) and retirees (~25%) are the standout segments. Blue-collar and services workers convert below average.

### What a business owner should do tomorrow
- **Score every prospect** with the tuned Decision Tree and route the **top 20% by predicted probability** to live agents first.
- **Pilot a "past-subscriber re-engagement" campaign** — likely the highest-ROI quick win identified by this analysis.
- **Re-allocate call volume from May/June/July into Mar/Sep/Oct/Dec** without growing total volume.
- **Prefer cellular over landline contact** by default.

### Important caveats
- We **dropped `duration`** because it leaks the target (UCI documentation explicitly warns about this). Public benchmarks that keep `duration` show inflated metrics not directly comparable to this analysis.
- Data is from **2008–2010**, a financial-crisis period. Re-train on recent data before deploying.
- We held out a single 80/20 split — production should use **time-based validation** (train on early months, test on later months) to confirm stability.

---

## 8. Next Steps & Recommendations

1. **Threshold tuning, not just probability ranking.** The 0.5 cutoff is suboptimal on imbalanced data — optimize the threshold by expected profit:
   $$\text{threshold}^* = \arg\max_t \;\; [\text{value per conversion} \cdot P(\text{yes}) - \text{call cost}]\bigg|_{t}$$
2. **Try gradient-boosted ensembles** (XGBoost, LightGBM, sklearn HistGradientBoosting) — typically lift tabular-marketing AUC by 2–4 points over a tuned Decision Tree.
3. **Address class imbalance explicitly** — `class_weight='balanced'`, `SMOTE`, or focal loss; compare against current pipeline.
4. **Add behavioural features** — RFM summaries, prior-product holdings, days-since-last-contact transformations.
5. **Productionize as a calibrated probability service.** Wrap the chosen pipeline in `CalibratedClassifierCV`, deploy via FastAPI, log predictions vs. outcomes for drift monitoring.
6. **A/B test in production.** Measure incremental subscription lift and per-call ROI against the current rule-based call list before full rollout.

---

## 9. Reproducibility

```powershell
cd "C:\Assignment Module 17"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter lab notebooks/assignment_17_1_bank_marketing.ipynb
# Run all cells (takes ~3 minutes after the dataset is cached;
# the default-config SVM cell is the slowest at ~10 hours and
# can be skipped — the grid-search SVM uses LinearSVC instead).
```

`random_state = 42` is fixed throughout, so results are reproducible.
