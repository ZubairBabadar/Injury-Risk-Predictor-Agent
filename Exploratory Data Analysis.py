"""
Step 4: Exploratory Data Analysis
Training Load Guardian - Injury Risk Prediction

Run this yourself and read through it - you should be able to explain
every chart it produces during your presentation Q&A.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------
df = pd.read_csv('day_approach_maskedID_timeseries.csv')

# Day-0 columns = today's training metrics (no suffix).
# .1 through .6 suffixes = the same metrics for the previous 6 days.
day0_cols = [
    'nr. sessions', 'total km', 'km Z3-4', 'km Z5-T1-T2', 'km sprinting',
    'strength training', 'hours alternative', 'perceived exertion',
    'perceived trainingSuccess', 'perceived recovery'
]

# ---------------------------------------------------------
# 2. Class balance - THE most important chart in this project.
# Shows how rare injury days are relative to non-injury days.
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))
counts = df['injury'].value_counts()
bars = ax.bar(['No Injury', 'Injury'], counts.values, color=['#4C72B0', '#C44E52'])
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, val + 500,
             f'{val:,}\n({val / len(df) * 100:.1f}%)',
             ha='center', fontsize=11, fontweight='bold')
ax.set_ylabel('Number of days')
ax.set_title('Class Balance: Injury vs Non-Injury Days', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('class_balance.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 3. Correlation matrix across day-0 training features.
# Tells us which variables move together (e.g. does more
# distance mean more perceived exertion?).
#
# IMPORTANT: correlation strength guide (use this vocabulary
# when you present, don't say "strong" for anything under 0.5):
#   0.0-0.1 negligible | 0.1-0.3 weak | 0.3-0.5 moderate
#   0.5-0.7 strong | 0.7-0.9 very strong
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 7))
corr = df[day0_cols].corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, ax=ax,
            square=True, cbar_kws={'label': 'Correlation'})
ax.set_title('Correlation Matrix: Training Load Features (Day 0)', fontsize=13, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 4. Distribution comparison: does the shape of a feature
# differ between injury and non-injury days?
# We filter out the -0.01 sentinel value (used for rest days
# on perceived-* columns) so it doesn't distort the histogram.
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))
features_to_plot = ['total km', 'km Z5-T1-T2', 'perceived exertion', 'perceived recovery']
for ax, feat in zip(axes.flat, features_to_plot):
    for label, name, color in [(0, 'No Injury', '#4C72B0'), (1, 'Injury', '#C44E52')]:
        data = df[df['injury'] == label][feat]
        if 'perceived' in feat:
            data = data[data >= 0]  # drop the -0.01 rest-day sentinel
        ax.hist(data, bins=30, alpha=0.5, label=name, color=color, density=True)
    ax.set_title(feat, fontsize=11, fontweight='bold')
    ax.legend(fontsize=9)
    ax.set_xlabel('Value')
    ax.set_ylabel('Density')
plt.suptitle('Feature Distributions: Injury vs Non-Injury Days', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('distributions.png', dpi=150)
plt.close()

# ---------------------------------------------------------
# 5. Raw correlation of each day-0 feature with the injury label.
# Expect these to be WEAK individually - injury is a cumulative
# effect across days, not a single-day event. This is the
# justification for using the full 7-day rolling window as
# features rather than just today's numbers.
# ---------------------------------------------------------
print("Correlation of each day-0 feature with injury label:")
print(df[day0_cols + ['injury']].corr()['injury'].sort_values(ascending=False))

print("\nSaved: class_balance.png, correlation_heatmap.png, distributions.png")