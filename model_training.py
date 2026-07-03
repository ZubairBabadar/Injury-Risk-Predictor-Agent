"""
Step 5 & 6: Model Training and Evaluation
Training Load Guardian - Injury Risk Prediction

Trains and compares two supervised classifiers:
  - Logistic Regression (interpretable baseline)
  - Random Forest (handles non-linear feature interactions)

"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, ConfusionMatrixDisplay,
    roc_curve, roc_auc_score, precision_score, recall_score, f1_score, accuracy_score
)

# ---------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------
df = pd.read_csv('day_approach_maskedID_timeseries.csv')

# Features = every training-load column (day 0 through day-6 rolling window).
# We exclude Athlete ID (not a real predictive feature, just an identifier),
# Date (just a row index, not meaningful), and injury (this is our target).
feature_cols = [c for c in df.columns if c not in ['Athlete ID', 'injury', 'Date']]
X = df[feature_cols]
y = df['injury']
groups = df['Athlete ID']  # used to split by athlete, not by row

print(f"Using {len(feature_cols)} features (full 7-day rolling window)")
print(f"Total rows: {len(df)}, Total athletes: {groups.nunique()}")

# ---------------------------------------------------------
# 2. Train/test split BY ATHLETE, not by row.
#
# Why: the same athlete appears many times (many days). If we randomly
# shuffled rows into train/test, the model could see 90% of an athlete's
# days in training and be tested on the other 10% of THE SAME athlete -
# that's data leakage, and it would make our test score look better than
# it really is. GroupShuffleSplit guarantees every athlete's rows go
# entirely into train OR entirely into test.
# ---------------------------------------------------------
splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(splitter.split(X, y, groups=groups))

X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

print(f"\nTrain: {len(X_train)} rows from {groups.iloc[train_idx].nunique()} athletes")
print(f"Test:  {len(X_test)} rows from {groups.iloc[test_idx].nunique()} athletes")
print(f"Train injury rate: {y_train.mean()*100:.2f}%")
print(f"Test injury rate:  {y_test.mean()*100:.2f}%")

# ---------------------------------------------------------
# 3. Scale features for Logistic Regression.
# Logistic Regression is sensitive to feature scale (km values range
# 0-55, perceived values range 0-1) - without scaling, large-range
# features would dominate the model for the wrong reasons.
# Random Forest doesn't need this (tree splits don't care about scale),
# but scaling doesn't hurt it either, so we reuse the same scaled data
# for consistency and only fit the scaler on TRAINING data to avoid leakage.
# ---------------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------------------------------------------------
# 4. Handle class imbalance with class_weight='balanced'.
# This tells the model to penalize mistakes on the rare "injury" class
# more heavily than mistakes on the common "no injury" class, roughly
# proportional to how rare it is (1.4% vs 98.6%). Without this, both
# models would likely just predict "no injury" almost every time.
# ---------------------------------------------------------
log_reg = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)

rf = RandomForestClassifier(
    n_estimators=200,       # number of trees
    max_depth=8,            # limits tree depth to reduce overfitting
    class_weight='balanced',
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_scaled, y_train)

# ---------------------------------------------------------
# 5. Evaluate both models.
#
# IMPORTANT: because of the 98.6/1.4 class imbalance, ACCURACY IS
# MISLEADING (a model that always predicts "no injury" gets 98.6%
# accuracy and is useless). We report precision, recall, F1, and
# ROC-AUC instead - these actually reflect how well the model catches
# real injuries.
#   - Recall: of all TRUE injuries, how many did we catch?
#   - Precision: of all days we FLAGGED as risky, how many really were?
#   - F1: balance between the two.
#   - ROC-AUC: overall ability to rank risky days above safe days.
# ---------------------------------------------------------
def evaluate(name, model, X_test_data, y_test, y_pred, y_proba):
    print(f"\n{'='*50}")
    print(f"{name}")
    print('='*50)
    print(f"Accuracy:  {accuracy_score(y_test, y_pred):.3f}  (misleading here - see notes)")
    print(f"Precision: {precision_score(y_test, y_pred):.3f}")
    print(f"Recall:    {recall_score(y_test, y_pred):.3f}")
    print(f"F1 Score:  {f1_score(y_test, y_pred):.3f}")
    print(f"ROC-AUC:   {roc_auc_score(y_test, y_proba):.3f}")
    print("\nFull classification report:")
    print(classification_report(y_test, y_pred, target_names=['No Injury', 'Injury']))

y_pred_lr = log_reg.predict(X_test_scaled)
y_proba_lr = log_reg.predict_proba(X_test_scaled)[:, 1]
evaluate("Logistic Regression", log_reg, X_test_scaled, y_test, y_pred_lr, y_proba_lr)

y_pred_rf = rf.predict(X_test_scaled)
y_proba_rf = rf.predict_proba(X_test_scaled)[:, 1]
evaluate("Random Forest", rf, X_test_scaled, y_test, y_pred_rf, y_proba_rf)

# ---------------------------------------------------------
# 6. Confusion matrices side by side (great for your results slide)
# ---------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, name, y_pred in [(axes[0], 'Logistic Regression', y_pred_lr),
                          (axes[1], 'Random Forest', y_pred_rf)]:
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['No Injury', 'Injury'])
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(name, fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrices.png', dpi=150)
plt.close()
print("\nSaved confusion_matrices.png")

# ---------------------------------------------------------
# 7. ROC curves comparison
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
for name, y_proba, color in [('Logistic Regression', y_proba_lr, '#4C72B0'),
                               ('Random Forest', y_proba_rf, '#C44E52')]:
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    auc = roc_auc_score(y_test, y_proba)
    ax.plot(fpr, tpr, label=f'{name} (AUC={auc:.3f})', color=color, linewidth=2)
ax.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Random guess')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curve Comparison', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('roc_curves.png', dpi=150)
plt.close()
print("Saved roc_curves.png")

# ---------------------------------------------------------
# 8. Feature importance from Random Forest (top 15)
# Shows which training-load variables the model relies on most.
# ---------------------------------------------------------
importances = pd.Series(rf.feature_importances_, index=feature_cols).sort_values(ascending=False)
top15 = importances.head(15)

fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top15.index[::-1], top15.values[::-1], color='#C44E52')
ax.set_xlabel('Feature Importance')
ax.set_title('Random Forest: Top 15 Most Important Features', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.close()
print("Saved feature_importance.png")

print("\nTop 10 features:")
print(importances.head(10))