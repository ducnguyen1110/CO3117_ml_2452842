"""W03 (release catch-up). One impurity/split routine for decision trees.

Interface (Appendix A):
    entropy(y) -> float                 Shannon entropy in bits of the label array y.
    gini(y) -> float                    Gini impurity of y.
    information_gain(y, mask) -> float  Entropy of y minus the weighted entropy of y[mask], y[~mask].
    best_threshold(x, y) -> (t, gain)   Best split x <= t on one continuous feature by information
                                        gain; t is a midpoint between two consecutive distinct values.
                                        Return (None, 0.0) when x has a single distinct value.
"""
import numpy as np

import numpy as np


def entropy(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return float(-np.sum(probs * np.log2(probs)))


def gini(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return float(1.0 - np.sum(probs ** 2))


def information_gain(y, mask):
    """
    Computes IG for binary split defined by boolean mask (True for left, False for right).
    """
    n = len(y)
    if n == 0:
        return 0.0
    n_l = np.sum(mask)
    n_r = n - n_l
    if n_l == 0 or n_r == 0:
        return 0.0

    h_parent = entropy(y)
    h_left = entropy(y[mask])
    h_right = entropy(y[~mask])
    return float(h_parent - (n_l / n * h_left + n_r / n * h_right))


def best_threshold(x, y):
    """
    Finds the best split threshold for 1D feature array x.
    Threshold candidates are midpoints between unique sorted values.
    Returns: (best_threshold, max_gain)
    """
    x = np.asarray(x)
    y = np.asarray(y)
    u = np.unique(x)
    if len(u) <= 1:
        return None, 0.0

    thresholds = (u[:-1] + u[1:]) / 2.0
    best_t = None
    best_gain = -1.0

    for t in thresholds:
        mask = x <= t
        gain = information_gain(y, mask)
        if gain > best_gain:
            best_gain = gain
            best_t = t

    return best_t, float(max(0.0, best_gain))


