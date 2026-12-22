# XGBoost Tabular Classification

Comparing **Logistic Regression**, **Random Forest** and **XGBoost** on a
loan-default style tabular problem, with leakage-free preprocessing,
cross-validated hyperparameter tuning, ROC analysis, threshold selection and
feature importance.

> **Provenance:** new portfolio project created with the help of Orion (an AI
> assistant) at Ebrahim Hosseini's request. It is not presented as solely his
> own unaided work.

## Data

Synthetic, generated inside the notebook with a fixed seed — no
download and no licence question. 8,000 rows, 9 features (6 numeric,
3 categorical), ~3–4% missing values in several columns, 20.4% positive
(default) rate, and a nonlinear decision boundary with interactions
(e.g. debt ratio hurts more when income is low).

## Method

- All preprocessing (median/mode imputation, one-hot encoding with
  `handle_unknown="ignore"`, scaling for the linear model) lives inside
  sklearn `Pipeline`s fitted on training folds only — no leakage.
- 80/20 stratified split; 5-fold CV ROC-AUC on the training set.
- XGBoost tuned with `RandomizedSearchCV` (16 candidates × 3 folds).
- Decision threshold chosen from cross-validated (out-of-fold) training
  predictions, then applied once to the test set.

## Results (test set, threshold 0.5 unless noted)

| Model | CV ROC-AUC | Test accuracy | Test F1 | Test ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.7588 | 0.8100 | 0.3059 | 0.7229 |
| Random Forest | 0.7477 | 0.8081 | 0.3007 | 0.7087 |
| XGBoost (default) | 0.7428 | 0.8031 | 0.3424 | 0.7127 |
| **XGBoost (tuned)** | **0.7713** | **0.8119** | 0.3112 | **0.7369** |

Best XGBoost parameters: `n_estimators=300, learning_rate=0.02, max_depth=3,
subsample=0.7, colsample_bytree=1.0, reg_lambda=1.0`.

At the F1-optimal threshold (0.25, chosen on training data only) the tuned
model reaches **recall 0.59 / precision 0.40 / F1 0.47** on the test set,
versus recall 0.21 at threshold 0.5 — threshold choice matters more than the
last AUC point.

Honest reading: tuned XGBoost wins, but by a modest margin; the synthetic
boundary is only partly nonlinear, so a linear model stays competitive.

## Run it

```bash
pip install -r requirements.txt
jupyter notebook xgboost_classification.ipynb
```

## Files

- `xgboost_classification.ipynb` — main notebook, executed step by step

## Limitations

Synthetic data (absolute numbers do not transfer to real lending), small
hyperparameter search, no probability calibration or fairness analysis.
