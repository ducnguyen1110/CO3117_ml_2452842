"""W05. Naive Bayes appropriate to your representation. Implement AT LEAST ONE of the two
classes below and leave the other raising NotImplementedError.

Interface (Appendix A):
    class GaussianNB(var_smoothing=1e-9)       continuous features; per-class variances use ddof = 0
                                               plus var_smoothing * (largest feature variance of X)
    class MultinomialNB(alpha=1.0)             count features, Laplace/Lidstone smoothing
        fit(X, y) -> self; attribute classes_ (sorted)
        predict_log_proba(X) -> (n, K) normalised log-posteriors, columns in classes_ order
        predict(X) -> labels from classes_
"""
import numpy as np


class GaussianNB:
    def __init__(self, var_smoothing=1e-9):
        self.var_smoothing = var_smoothing
        self.classes_ = None
        self.class_priors_ = None
        self.theta_ = None
        self.var_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

       
        self.classes_ = np.sort(np.unique(y))
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)

        self.class_priors_ = np.zeros(n_classes, dtype=float)
        self.theta_ = np.zeros((n_classes, n_features), dtype=float)
        self.var_ = np.zeros((n_classes, n_features), dtype=float)

  
        epsilon = self.var_smoothing

        for idx, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.class_priors_[idx] = X_c.shape[0] / float(n_samples)
            self.theta_[idx, :] = np.mean(X_c, axis=0)
            self.var_[idx, :] = np.var(X_c, axis=0, ddof=0) + epsilon

        return self


class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        raise NotImplementedError

    def predict_log_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
