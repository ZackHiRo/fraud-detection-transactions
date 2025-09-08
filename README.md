# Fraud Detection on Financial Transactions

End‑to‑end fraud‑risk scoring for card transactions. Focused on highly imbalanced learning, business‑aligned evaluation, and deployability. Includes training code, cost‑sensitive thresholding, interpretability, and a Streamlit app for batch scoring.

Highlights:
- Primary metric: PR‑AUC (robust under class imbalance)
- Cost‑sensitive thresholding: minimize `Cost = 1*FP + 25*FN`
- Models: Scaled Logistic Regression baseline, XGBoost (production pick)
- Interpretability: SHAP summary plots
- App: Streamlit demo that scores uploaded CSVs

## Project structure

```
fraud-detection-transactions/
├─ README.md
├─ requirements.txt
├─ data/
│  ├─ raw/
│  ├─ interim/
│  └─ processed/
├─ notebooks/
│  ├─ 01_eda.ipynb
│  ├─ 02_feature_exploration.ipynb
│  └─ 03_threshold_tuning.ipynb
├─ src/
│  ├─ config.py
│  ├─ utils_io.py
│  ├─ data_prep.py
│  ├─ features.py
│  ├─ models.py
│  ├─ train.py
│  ├─ evaluate.py
│  ├─ explain.py
│  └─ infer.py
└─ app/
   └─ streamlit_app.py
```

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Data: place the Kaggle Credit Card Fraud CSV at `data/raw/creditcard.csv`. If it has `Class` as label, code renames to `is_fraud` automatically.

## Train

```bash
python -m src.train
```

This will:
- Split data with stratification
- Train Logistic Regression (with `StandardScaler`) and XGBoost
- Print metrics at default and cost‑optimal thresholds
- Save the XGBoost model to `models/xgb_model.joblib` (used by the app)

## Streamlit demo

```bash
streamlit run app/streamlit_app.py
```

Usage in the app:
- Upload a CSV with feature columns (`Time`, `V1`..`V28`, `Amount`).
- If `Class`/`is_fraud` exists, it is dropped automatically.
- The app aligns columns to the trained model’s expected features and outputs a `fraud_risk` score per row.

## Methodology
- Imbalance handling: class weights for Logistic Regression; `scale_pos_weight` for XGBoost.
- Evaluation: PR‑AUC (primary), ROC‑AUC, and cost‑sensitive threshold selection via `src.evaluate.find_threshold`.
- Reproducibility: fixed random seed and deterministic split; dependency‑pinned `requirements.txt`.
- Interpretability: optional SHAP summary plots (`src/explain.py`).

## Results (sample run)
From a representative run on the Kaggle dataset split:
- Logistic Regression (scaled): PR‑AUC ≈ 0.75, ROC‑AUC ≈ 0.97
  - Best‑cost threshold ~ 0.74 → TP=87, FP=92, TN=56772, FN=11, Cost=367
- XGBoost: PR‑AUC ≈ 0.87, ROC‑AUC ≈ 0.986
  - Best‑cost threshold ~ 0.268 → TP=87, FP=46, TN=56818, FN=11, Cost=321

Why it matters: At similar recall, XGBoost reduces false positives and overall business cost; it’s the recommended production model here.

## SQL (optional, feature engineering at source)
`notebooks/` and the README include an example SQL snippet for velocity features (counts/sums over 24h windows). In practice you can compute aggregates in your warehouse and join at scoring time.

## Repository structure
