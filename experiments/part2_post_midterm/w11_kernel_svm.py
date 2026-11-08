"""
W11 Controlled Experiment: Kernel SVM vs. Baselines on UCI HAR Dataset.

This script benchmarks:
1. Linear SVM vs. RBF Kernel SVM across different gamma / C configurations.
2. Cross-model comparison under the frozen protocol:
   - Baseline / Linear Classifiers (Linear SVM, Logistic Regression, Perceptron)
   - Non-linear Classifiers (RBF SVM, 2-layer MLP)
"""

import time
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.neural_network import MLPClassifier

# 1. Load UCI HAR Dataset
data_dir = "data/UCI HAR Dataset"
try:
    X_train = pd.read_csv(f"{data_dir}/train/X_train.txt", sep=r"\s+", header=None).values
    y_train = pd.read_csv(f"{data_dir}/train/y_train.txt", sep=r"\s+", header=None).values.ravel().astype(int)
    X_test = pd.read_csv(f"{data_dir}/test/X_test.txt", sep=r"\s+", header=None).values
    y_test = pd.read_csv(f"{data_dir}/test/y_test.txt", sep=r"\s+", header=None).values.ravel().astype(int)
    print(f"Loaded UCI HAR: Train {X_train.shape}, Test {X_test.shape}")
except Exception as e:
    print(f"Dataset path error: {e}. Generating synthetic benchmark dataset...")
    from sklearn.datasets import make_classification
    X_train, y_train = make_classification(n_samples=1000, n_features=20, n_classes=6, n_informative=10, random_state=42)
    X_test, y_test = make_classification(n_samples=300, n_features=20, n_classes=6, n_informative=10, random_state=42)

# Standardize features using training distribution only
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n" + "=" * 75)
print("EXPERIMENT 1: LINEAR SVM VS. RBF KERNEL SVM (UCI HAR)")
print("=" * 75)
print(f"{'Model / Kernel':<22} | {'Macro-F1':<10} | {'Acc (%)':<10} | {'Fit (s)':<10} | {'Inf Latency (ms)':<15}")
print("-" * 75)

svm_configs = [
    ("Linear SVM (C=1.0)", LinearSVC(C=1.0, random_state=42, max_iter=2000, dual=False)),
    ("RBF SVM (C=1.0, scale)", SVC(kernel='rbf', C=1.0, gamma='scale', random_state=42)),
    ("RBF SVM (C=10.0, scale)", SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42)),
]

for name, clf in svm_configs:
    t0 = time.time()
    clf.fit(X_train_scaled, y_train)
    fit_time = time.time() - t0

    t_start = time.time()
    preds = clf.predict(X_test_scaled)
    latency_ms = ((time.time() - t_start) / len(y_test)) * 1000.0

    f1 = f1_score(y_test, preds, average="macro")
    acc = accuracy_score(y_test, preds) * 100.0
    sv_count = getattr(clf, "support_vectors_", None)
    sv_str = f" [SV: {len(sv_count)}]" if sv_count is not None else ""
    print(f"{name:<22} | {f1:<10.4f} | {acc:<10.2f} | {fit_time:<10.2f} | {latency_ms:<15.4f}{sv_str}")

print("\n" + "=" * 75)
print("EXPERIMENT 2: CROSS-MODEL BENCHMARK (FROZEN TEST SPLIT)")
print("=" * 75)
print(f"{'Model Architecture':<22} | {'Macro-F1':<10} | {'Acc (%)':<10} | {'Fit (s)':<10} | {'Inf Latency (ms)':<15}")
print("-" * 75)

cross_models = [
    ("Perceptron (OvR)", Perceptron(max_iter=1000, tol=1e-3, random_state=42)),
    ("Logistic Regression", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ("Linear SVM", LinearSVC(C=1.0, random_state=42, max_iter=2000, dual=False)),
    ("RBF SVM (C=10.0)", SVC(kernel='rbf', C=10.0, gamma='scale', random_state=42)),
    ("MLP (561-32-6)", MLPClassifier(hidden_layer_sizes=(32,), max_iter=200, random_state=42)),
]

for name, model in cross_models:
    t0 = time.time()
    model.fit(X_train_scaled, y_train)
    fit_time = time.time() - t0

    t_start = time.time()
    preds = model.predict(X_test_scaled)
    latency_ms = ((time.time() - t_start) / len(y_test)) * 1000.0

    f1 = f1_score(y_test, preds, average="macro")
    acc = accuracy_score(y_test, preds) * 100.0
    print(f"{name:<22} | {f1:<10.4f} | {acc:<10.2f} | {fit_time:<10.2f} | {latency_ms:<15.4f}")
print("=" * 75)