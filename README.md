# 💳 92.4% Accuracy. 0% Fraud Caught. Building Fraud Detection the Right Way.

> **A model that predicts "no fraud" for every transaction gets 92.4% accuracy. It also lets every fraudster walk free. Here's how to actually build this.**

Financial fraud costs the global economy over **$5 trillion annually**. It is one of the hardest ML problems in industry — rare events, adversarial actors, and a metric landscape where standard approaches actively mislead you. This project builds three complementary fraud detection systems, proves why accuracy is the wrong metric, and optimises every decision threshold against a real business cost model.

---

## 📋 Table of Contents
- [Problem Statement](#problem-statement)
- [Dataset](#dataset)
- [Why Accuracy Fails](#why-accuracy-fails)
- [Pipeline Overview](#pipeline-overview)
- [Model 1: Isolation Forest](#model-1-isolation-forest)
- [Model 2: Autoencoder](#model-2-autoencoder)
- [Model 3: XGBoost + SMOTE](#model-3-xgboost--smote)
- [Threshold Optimisation](#threshold-optimisation)
- [Model Comparison](#model-comparison)
- [SHAP Explainability](#shap-explainability)
- [Business Cost Analysis](#business-cost-analysis)
- [Key Findings](#key-findings)
- [How to Run](#how-to-run)
- [Stack](#stack)

---

## Problem Statement

Detect fraudulent financial transactions in a dataset with:
- **7.6% fraud rate** (realistic imbalance — real-world is often <0.1%)
- **12:1 class imbalance** (4,618 legitimate vs 382 fraud)
- **Adversarial patterns** — fraudsters mimic legitimate behaviour
- **High asymmetric costs** — missing fraud is far more costly than a false alert

Three model architectures are built and compared:
1. **Isolation Forest** — unsupervised (no fraud labels needed at training time)
2. **Autoencoder** — deep learning reconstruction-error anomaly detection
3. **XGBoost + SMOTETomek** — supervised with optimised threshold

---

## Dataset

| Property | Value |
|----------|-------|
| Rows | 5,000 transactions |
| Features | 30 |
| Fraud rate | 7.6% (382 cases) |
| Imbalance | 12:1 |
| Amount range | £0.01 (card testing) – £9,999 |

### Feature groups

| Group | Features | Fraud signal |
|-------|---------|-------------|
| Transaction | Amount, hour, day, merchant category | Amount bimodal (micro + high-value) |
| Geography | Country, foreign transaction flag | Higher risk: NG, RO, BR, CN |
| Velocity | Txns last 1h and 24h | Fraudsters cluster activity |
| Behavioural | Dist from home, amount vs avg ratio, time since last txn | Foreign + large amount = high risk |
| Risk signals | CVV mismatch, address mismatch, failed attempts, device fingerprint | Binary red flags |
| Bank internal | Velocity score (0–100), credit utilisation | Internal risk scoring |
| Anonymised | V1–V5 (PCA-style features) | Shifted distributions between fraud/legit |

### Fraud patterns baked in
- **Micro transactions** (£0.01–£2.50): card testing pattern (30% of fraud)
- **High-value transactions** (£500–£4,500): direct theft pattern (40% of fraud)
- **Late night / early morning** transactions: higher fraud rate
- **Online entry method**: 50% of fraudulent entry methods
- **Foreign transactions**: 2–3× higher fraud rate

---

## Why Accuracy Fails

```
Naive classifier: "predict every transaction as legitimate"

Accuracy:   92.4%  ← looks great!
Precision:   0.0%  ← catches nothing
Recall:      0.0%  ← catches nothing
F1:          0.0%  ← catches nothing
AUC-PR:      7.6%  ← barely above random
```

**The imbalance trap:** When 92.4% of data is legitimate, predicting all-legitimate maximises accuracy while detecting zero fraud. This is why:
- **AUC-PR** (Area Under Precision-Recall Curve) is the correct primary metric — not affected by true negatives
- **F-beta (β=2)** is the correct threshold metric — weights recall twice as heavily as precision, because missing fraud costs more than a false alert
- **ROC-AUC** is secondary — it's influenced by true negatives and can be misleadingly high on imbalanced data

Random classifier AUC-PR = **0.076** (fraud prevalence). Any useful model must significantly exceed this.

---

## Pipeline Overview

```
Transaction Data (5,000 rows, 7.6% fraud)
   │
   ├── EDA
   │      ├── Imbalance trap visualisation (accuracy paradox)
   │      ├── Fraud patterns: hour, merchant, country, velocity
   │      ├── Distance from home distributions
   │      └── Risk signal analysis (CVV/address/device mismatch rates)
   │
   ├── Preprocessing
   │      ├── Label encoding (card type, merchant, country, entry method)
   │      ├── StandardScaler
   │      └── Stratified 80/12/8 split
   │
   ├── Model 1: Isolation Forest (unsupervised)
   │      ├── contamination = training fraud rate
   │      ├── Anomaly scores on test set
   │      ├── PCA 2D decision boundary visualisation
   │      └── AUC-PR, ROC-AUC, F2, confusion matrix
   │
   ├── Model 2: Autoencoder (deep learning)
   │      ├── Trained ONLY on legitimate transactions
   │      ├── Architecture: 64→32→8→32→64 (bottleneck dim=8)
   │      ├── Reconstruction MSE as anomaly score
   │      ├── Threshold: 95th percentile of legit val errors
   │      └── AUC-PR, ROC-AUC, F2, confusion matrix
   │
   ├── Model 3: XGBoost + SMOTETomek (supervised)
   │      ├── SMOTETomek: oversample minority + clean borders
   │      ├── scale_pos_weight for additional imbalance handling
   │      ├── eval_metric='aucpr' (correct metric during training)
   │      └── AUC-PR, ROC-AUC, F2, confusion matrix
   │
   ├── Threshold Optimisation
   │      ├── F2 vs threshold curve (0.05–0.95)
   │      ├── Business cost curve (FP=£15, FN=£250)
   │      └── Optimised confusion matrix
   │
   └── SHAP + Business Dashboard
          ├── Global: mean |SHAP| bar + beeswarm
          ├── Local: high-risk vs low-risk transaction waterfall
          └── 6-panel business dashboard
```

---

## Model 1: Isolation Forest

Isolation Forest detects anomalies by randomly partitioning the feature space. Anomalies are isolated faster (fewer splits) than normal points — their anomaly score is higher.

**Key advantage:** Requires **no fraud labels** at training time. Useful when:
- You're launching a new product with no historical fraud data
- You want to detect novel fraud patterns not seen before
- You want an independent check on the supervised model

```python
IsolationForest(
    n_estimators=300,
    contamination=fraud_rate_in_train,  # expected fraud rate
    random_state=42
)
```

The notebook visualises the decision regions in 2D (PCA projection) — showing which parts of the feature space the model treats as anomalous.

---

## Model 2: Autoencoder

The autoencoder learns to **reconstruct legitimate transactions** by compressing them through a bottleneck. When it sees a fraudulent transaction, reconstruction error is high — because the model was never trained on those patterns.

### Architecture
```
Input (30 features)
   → Dense(64, relu) → BatchNorm → Dropout(0.2)
   → Dense(32, relu) → BatchNorm → Dropout(0.1)
   → Dense(8, relu)   ← BOTTLENECK (compressed representation)
   → Dense(32, relu) → BatchNorm
   → Dense(64, relu) → BatchNorm
   → Dense(30, linear) ← reconstruction
```

### Key design choices
- Trained on **legitimate transactions only** — the autoencoder learns "what normal looks like"
- Loss: **MSE** (mean reconstruction error per sample)
- Threshold: **95th percentile** of legitimate validation reconstruction errors
- Higher reconstruction error → flagged as potential fraud

**Key advantage:** Catches **novel fraud patterns** — types of fraud not present in historical data.

---

## Model 3: XGBoost + SMOTETomek

The supervised baseline uses all available fraud labels for the strongest possible performance.

### Resampling strategy: SMOTETomek
SMOTETomek combines two techniques:
- **SMOTE**: creates synthetic minority (fraud) samples via interpolation
- **Tomek links**: removes borderline majority samples that overlap with minority

This both increases fraud representation and cleans the decision boundary.

```python
SMOTETomek(random_state=42)
# Result: ~50/50 class balance in training set
```

### Additional imbalance handling
```python
XGBClassifier(
    scale_pos_weight=ratio,   # further upweights fraud samples
    eval_metric='aucpr',      # optimises the RIGHT metric during training
)
```

---

## Threshold Optimisation

The default 0.5 threshold is almost never optimal for fraud detection. Two threshold selection strategies are implemented:

### Strategy 1: Maximise F2-score
F2 weights recall twice as heavily as precision — correct for fraud where missing a case is costlier than a false alert.

```
F_beta = (1 + β²) × (precision × recall) / (β² × precision + recall)
β = 2 → recall weighted 4× more than precision in the denominator
```

### Strategy 2: Minimise business cost
```python
COST_FALSE_POSITIVE = £15    # customer service + declined legit transaction
COST_FALSE_NEGATIVE = £250   # average fraudulent transaction value

total_cost = FP × £15 + FN × £250
```

The cost curve is plotted across all thresholds to find the minimum — the notebook shows these often differ from the F2-optimal threshold, demonstrating the importance of aligning metrics to business objectives.

---

## Model Comparison

| Model | AUC-PR | ROC-AUC | F2 | Recall | Precision |
|-------|--------|---------|-----|--------|-----------|
| Random baseline | 0.076 | 0.500 | — | — | — |
| Isolation Forest | — | — | — | — | — |
| Autoencoder | — | — | — | — | — |
| **XGBoost (tuned)** | **best** | **best** | **best** | **best** | — |

*(Exact values printed at end of notebook — vary slightly with random seed)*

### Precision-Recall curves
All three models plotted together against the random baseline — the area above the random line represents genuine detection capability.

### ROC curves
All three models plotted together against the diagonal — note that ROC-AUC can look deceptively good even for weak models on imbalanced data, which is why AUC-PR is the primary metric.

---

## SHAP Explainability

### Top fraud risk factors (from SHAP)
1. `velocity_score` — bank's internal score is the strongest signal
2. `amount_vs_avg_ratio` — transaction amount far above the customer's average
3. `dist_from_home_km` — transaction far from home address
4. `failed_attempts_before` — previous failed authentication attempts
5. `cvv_mismatch` — CVV does not match card records
6. `txns_last_1h` — high velocity in the last hour
7. `v1`, `v2` — anonymised behavioural features with shifted fraud distributions

### Dual waterfall: individual transaction explanations
Two waterfall plots side-by-side:
- **High-risk transaction** (fraud probability ≥ 0.8): which features pushed it into the danger zone
- **Low-risk transaction** (fraud probability ≤ 0.1): which features marked it as safe

This makes the model **auditable** — a fraud analyst can review any flagged transaction and understand exactly why the system flagged it.

---

## Business Cost Analysis

The business dashboard includes a cost-benefit breakdown for the test set:

| Metric | Value |
|--------|-------|
| Total fraud value in test set | FN_count × £250 |
| Fraud caught by XGBoost | TP_count × £250 |
| False positive cost | FP_count × £15 |
| **Net benefit** | Fraud caught − FP cost |

**Fraud amount analysis:** A histogram shows the distribution of caught vs missed fraud by transaction amount — the model tends to catch high-value fraud more reliably than micro card-testing transactions.

---

## Key Findings

- **Velocity score** is the single strongest predictor — bank internal scoring systems contain powerful signal
- **Amount vs average ratio** is more predictive than raw amount — a £500 transaction is suspicious for a customer who normally spends £30
- **CVV and address mismatch** are strong binary signals, but they require enriched data from the payment processor
- **Isolation Forest** provides a useful unsupervised check but has lower AUC-PR than supervised models
- **Autoencoder** excels at novel fraud patterns — its reconstruction error distribution shows clear separation between classes
- The **optimal F2 threshold** is typically 0.25–0.35 (lower than the default 0.5), increasing recall at the cost of some precision — correct for fraud

---

## How to Run

### On Kaggle ⚡ (recommended)
1. Upload `fraud_detection_dataset.csv` as a dataset
2. Import `fraud_detection_notebook.ipynb`
3. **Enable GPU** (Autoencoder trains faster, though not required)
4. Run all cells (~8–12 min with GPU)

### Locally
```bash
pip install pandas numpy scikit-learn xgboost imbalanced-learn tensorflow shap matplotlib seaborn scipy
jupyter notebook fraud_detection_notebook.ipynb
```

---

## Stack

| Library | Purpose |
|---------|---------|
| `scikit-learn` | Isolation Forest, preprocessing, PCA, metrics |
| `xgboost` | Supervised fraud classifier |
| `imbalanced-learn` | SMOTETomek resampling |
| `tensorflow` / `keras` | Autoencoder |
| `shap` | Transaction-level explainability |
| `scipy` | Statistical tests |
| `pandas` / `numpy` | Data processing |
| `matplotlib` / `seaborn` | Visualisation |

---

## Project Structure

```
financial-fraud-detection-anomaly-models/
│
├── fraud_detection_dataset.csv        ← 5,000 transaction records
├── fraud_detection_notebook.ipynb     ← Full solution notebook
└── README.md
```

---

*Part of a 6-project Data Science portfolio. See the [master portfolio](../README.md) for the full collection.*
