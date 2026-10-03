"""W03. Rosenblatt perceptron.

Interface (Appendix A):
    perceptron_update(w, b, x, y, lr) -> (w, b)
        One update on one example; y is -1 or +1. If y * (w @ x + b) <= 0 then
        w <- w + lr * y * x and b <- b + lr * y, otherwise w, b are returned unchanged.
    class Perceptron(lr=1.0, max_epochs=100, seed=0)
        fit(X, y) with y in {-1, +1}; returns self. Attributes w_, b_.
        predict(X) -> array of -1 / +1.
"""
import numpy as np


def perceptron_update(w, b, x, y, lr):
    activation = y * (np.dot(w, x) + b)
    if activation <= 0:
        w_new = w + lr * y * x
        b_new = b  + lr *y *x
        return w_new, b_new
    return w, b


class Perceptron:
    def __init__(self, lr=1.0, max_epochs=100, seed=0):
        self.lr, self.max_epochs, self.seed = lr, max_epochs, seed
        self.w_ = None
        self.b_ = 0.0

    def fit(self, X, y):
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X.shape
        self.w_ = np.zeros(n_features)
        self.b_ = 0.0

        for _ in range(self.max_epochs):
            for i in range(n_samples):
                self.w_, self.b_ = perceptron_update(
                    self.w_, self.b_, X[i], y[i], self.lr
                )
        return self

    def predict(self, X):
       
        raw_pred = np.dot(X, self.w_) + self.b_
        return np.where(raw_pred >= 0, 1, 0)