"""W10 Controlled Experiment: Linear SVM on UCI HAR Dataset.

This script investigates:
1. Feature scaling sensitivity: Unscaled raw features vs StandardScaler.
2. Margin-violation trade-off: Effect of varying parameter C on Macro-F1 and runtime.
"""

import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

# 1. Load UCI HAR Dataset (adjust path if needed)
data_dir = "data/UCI HAR Dataset"
try:
  X_train = pd.read_csv(
      f"{data_dir}/train/X_train.txt", sep=r"\s+", header=None
  ).values
  y_train = (
      pd.read_csv(f"{data_dir}/train/y_train.txt", sep=r"\s+", header=None)
      .values.ravel()
      .astype(int)
  )
  X_test = pd.read_csv(
      f"{data_dir}/test/X_test.txt", sep=r"\s+", header=None
  ).values
  y_test = (
      pd.read_csv(f"{data_dir}/test/y_test.txt", sep=r"\s+", header=None)
      .values.ravel()
      .astype(int)
  )
  print(f"Loaded UCI HAR: Train {X_train.shape}, Test {X_test.shape}")
except Exception as e:
  # Fallback synthetic benchmark if dataset directory is unavailable
  print(f"Dataset path error: {e}. Generating synthetic benchmark dataset...")
  from sklearn.datasets import make_classification

  X_train, y_train = make_classification(
      n_samples=1000,
      n_features=20,
      n_classes=6,
      n_informative=10,
      random_state=42,
  )
  X_test, y_test = make_classification(
      n_samples=300,
      n_features=20,
      n_classes=6,
      n_informative=10,
      random_state=42,
  )

print("\n" + "=" * 60)
print("EXPERIMENT 1: SENSITIVITY TO FEATURE SCALING (C = 1.0)")
print("=" * 60)

# Evaluate unscaled raw features
svm_raw = LinearSVC(C=1.0, random_state=42, max_iter=2000, dual=False)
t0 = time.time()
svm_raw.fit(X_train, y_train)
raw_fit_time = time.time() - t0
raw_preds = svm_raw.predict(X_test)
raw_f1 = f1_score(y_test, raw_preds, average="macro")
raw_acc = accuracy_score(y_test, raw_preds) * 100
print(
    f"Unscaled Features -> Macro-F1: {raw_f1:.4f} | Accuracy: {raw_acc:.2f}% |"
    f" Fit Time: {raw_fit_time:.2f}s"
)

# Fit StandardScaler on training distribution only (leakage prevention)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Evaluate scaled features
svm_scaled = LinearSVC(C=1.0, random_state=42, max_iter=2000, dual=False)
t0 = time.time()
svm_scaled.fit(X_train_scaled, y_train)
scaled_fit_time = time.time() - t0
scaled_preds = svm_scaled.predict(X_test_scaled)
scaled_f1 = f1_score(y_test, scaled_preds, average="macro")
scaled_acc = accuracy_score(y_test, scaled_preds) * 100
print(
    f"StandardScaler    -> Macro-F1: {scaled_f1:.4f} | Accuracy: {scaled_acc:.2f}% |"
    f" Fit Time: {scaled_fit_time:.2f}s"
)

print("\n" + "=" * 60)
print("EXPERIMENT 2: REGULARIZATION SENSITIVITY (C PARAMETER SEARCH)")
print("=" * 60)
print("C Value    | Test Macro-F1   | Test Acc (%)    | Fit Time (s)")

print("-" * 60)

c_candidates = [0.01, 0.1, 1.0, 10.0]
for c_val in c_candidates:
  clf = LinearSVC(C=c_val, random_state=42, max_iter=2000, dual=False)
  t0 = time.time()
  clf.fit(X_train_scaled, y_train)
  fit_time = time.time() - t0

  preds = clf.predict(X_test_scaled)
  f1 = f1_score(y_test, preds, average="macro")
  acc = accuracy_score(y_test, preds) * 100
  print(f"{c_val:<10} | {f1:<15.4f} | {acc:<15.2f} | {fit_time:<12.2f}")
print("=" * 60)