"""
Step 5b: Feature Engineering - Acute:Chronic Workload Ratio (ACWR)
Training Load Guardian - Injury Risk Prediction

ACWR is a real metric used in sports science research. It compares an
athlete's recent training load (acute, ~7 days) to their longer-term
average load (chronic, ~28 days).

  ACWR = (avg daily km, last 7 days) / (avg daily km, last 28 days)

Idea: a ratio far above 1.0 means the athlete has recently trained much
harder than their body is "used to" - a classic overtraining/injury risk
signal in real sports science literature. A ratio near 1.0 means training
load is stable.

We test whether adding this ONE engineered feature improves a plain
Logistic Regression, compared to just throwing in 70 raw daily numbers
(what we did in 02_train_models.py).
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

df = pd.read_csv('day_approach_maskedID_timeseries.csv')

# ---------------------------------------------------------
# 1. Build the ACWR feature.
# Sort each athlete's rows by Date (their personal day index), then use
# a rolling window over consecutive rows to approximate 7-day and
# 28-day averages. min_periods=1 means early rows (before an athlete
# has 28 days of history) still get a value, just based on less data -
# a limitation worth mentioning in your presentation.
# ---------------------------------------------------------
df = df.sort_values(['Athlete ID', 'Date']).reset_index(drop=True)

df['acute_7d'] = (
    df.groupby('Athlete ID')['total km']
      .transform(lambda s: s.rolling(window=7, min_periods=1).mean())
)
df['chronic_28d'] = (
    df.groupby('Athlete ID')['total km']
      .transform(lambda s: s.rolling(window=28, min_periods=1).mean())
)
# add small epsilon to avoid division by zero on rest stretches
df['ACWR'] = df['acute_7d'] / (df['chronic_28d'] + 1e-6)

print("ACWR summary stats:")
print(df['ACWR'].describe())
print(f"\nMean ACWR on injury days:     {df[df['injury']==1]['ACWR'].mean():.3f}")
print(f"Mean ACWR on non-injury days:  {df[df['injury']==0]['ACWR'].mean():.3f}")
print(f"Correlation of ACWR with injury: {df[['ACWR','injury']].corr().iloc[0,1]:.4f}")

# ---------------------------------------------------------
# 2. Rebuild train/test split (same athlete-based split logic as before)
# ---------------------------------------------------------
base_feature_cols = [c for c in df.columns
                      if c not in ['Athlete ID', 'injury', 'Date', 'acute_7d', 'chronic_28d', 'ACWR']]
groups = df['Athlete ID']
y = df['injury']

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(df, y, groups=groups))

def run_logreg(feature_cols, label):
    X = df[feature_cols]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    print(f"\n=== {label} ===")
    print(f"Features used: {len(feature_cols)}")
    print(f"Test AUC:  {roc_auc_score(y_test, y_proba):.3f}")
    print(f"Precision: {precision_score(y_test, y_pred):.3f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
    print(f"F1:        {f1_score(y_test, y_pred):.3f}")
    return roc_auc_score(y_test, y_proba)

def run_rf(feature_cols, label):
    X = df[feature_cols]
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Random Forest doesn't need scaling, but we reuse it for consistency
    # with the logistic regression pipeline (doesn't change tree splits).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = RandomForestClassifier(
        n_estimators=200, max_depth=8, class_weight='balanced',
        random_state=42, n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_proba = model.predict_proba(X_test_scaled)[:, 1]

    train_auc = roc_auc_score(y_train, model.predict_proba(X_train_scaled)[:, 1])
    test_auc = roc_auc_score(y_test, y_proba)

    print(f"\n=== {label} ===")
    print(f"Features used: {len(feature_cols)}")
    print(f"Train AUC: {train_auc:.3f}  (for overfitting check)")
    print(f"Test AUC:  {test_auc:.3f}")
    print(f"Precision: {precision_score(y_test, y_pred):.3f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
    print(f"F1:        {f1_score(y_test, y_pred):.3f}")
    return test_auc

# ---------------------------------------------------------
# 3. Compare: baseline (70 raw features) vs baseline + ACWR
#    for BOTH Logistic Regression and Random Forest
# ---------------------------------------------------------
print("\n" + "#"*50)
print("# LOGISTIC REGRESSION")
print("#"*50)
lr_auc_baseline = run_logreg(base_feature_cols, "Baseline (70 raw features)")
lr_auc_with_acwr = run_logreg(base_feature_cols + ['ACWR'], "Baseline + ACWR feature")

print("\n" + "#"*50)
print("# RANDOM FOREST")
print("#"*50)
rf_auc_baseline = run_rf(base_feature_cols, "Baseline (70 raw features)")
rf_auc_with_acwr = run_rf(base_feature_cols + ['ACWR'], "Baseline + ACWR feature")

print(f"\n{'='*50}")
print("SUMMARY: AUC change from adding ACWR")
print('='*50)
print(f"Logistic Regression: {lr_auc_baseline:.3f} -> {lr_auc_with_acwr:.3f}  ({lr_auc_with_acwr - lr_auc_baseline:+.3f})")
print(f"Random Forest:       {rf_auc_baseline:.3f} -> {rf_auc_with_acwr:.3f}  ({rf_auc_with_acwr - rf_auc_baseline:+.3f})")