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
        self.var_smoothing = float(var_smoothing)
        self.classes_ = None
        self.priors_ = None
        self.means_ = None
        self.vars_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        
        self.classes_ = np.sort(np.unique(y))
        n_samples, n_features = X.shape
        n_classes = len(self.classes_)

        self.priors_ = np.zeros(n_classes)
        self.means_ = np.zeros((n_classes, n_features))
        self.vars_ = np.zeros((n_classes, n_features))

        
        epsilon = self.var_smoothing * float(np.var(X, axis=0).max())

       
        for i, c in enumerate(self.classes_):
            X_c = X[y == c]
            self.priors_[i] = len(X_c) / n_samples
            self.means_[i] = np.mean(X_c, axis=0)
            self.vars_[i] = np.var(X_c, axis=0, ddof=0) + epsilon

        return self

    def predict_log_proba(self, X):
        X = np.asarray(X, dtype=float)
        n_samples = X.shape[0]
        n_classes = len(self.classes_)

       
        log_joint = np.zeros((n_samples, n_classes))

        for i in range(n_classes):
            mean = self.means_[i]
            var = self.vars_[i]
            log_prior = np.log(self.priors_[i])

            
            log_likelihood = -0.5 * np.sum(np.log(2.0 * np.pi * var)) \
                             - 0.5 * np.sum(((X - mean) ** 2) / var, axis=1)

            log_joint[:, i] = log_prior + log_likelihood

      
        max_val = np.max(log_joint, axis=1, keepdims=True)
        log_evidence = max_val + np.log(np.sum(np.exp(log_joint - max_val), axis=1, keepdims=True))
        return log_joint - log_evidence

    def predict(self, X):
        log_prob = self.predict_log_proba(X)
        return self.classes_[np.argmax(log_prob, axis=1)]


class MultinomialNB:
    def __init__(self, alpha=1.0):
        self.alpha = alpha

    def fit(self, X, y):
        raise NotImplementedError

    def predict_log_proba(self, X):
        raise NotImplementedError

    def predict(self, X):
        raise NotImplementedError
