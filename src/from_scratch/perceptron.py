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
    w_curr = np.asarray(w, dtype=float)
    b_curr = float(b)
    x_curr = np.asarray(x, dtype=float)
    y_curr = float(y)

    activation = y_curr * (np.dot(w_curr, x_curr) + b_curr)
    if activation <= 0.0:
        w_next = w_curr + lr * y_curr * x_curr
        b_next = b_curr + lr * y_curr
        return w_next, b_next
    return w_curr, b_curr
  


class Perceptron:
    def __init__(self, lr=1.0, max_epochs=100, seed=0):
        self.lr = float(lr)
        self.max_epochs = int(max_epochs)
        self.seed = int(seed)
        self.w_ = None
        self.b_ = None

    def fit(self, X, y):
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=float)

        n_samples, n_features = X_arr.shape
        self.w_ = np.zeros(n_features, dtype=float)
        self.b_ = 0.0

        for _ in range(self.max_epochs):
            errors = 0
            for i in range(n_samples):
                w_prev = self.w_
                b_prev = self.b_
                self.w_, self.b_ = perceptron_update(
                    self.w_, self.b_, X_arr[i], y_arr[i], self.lr
                )
                if not (np.array_equal(self.w_, w_prev) and self.b_ == b_prev):
                    errors += 1
            if errors == 0:
                break
        return self

    def predict(self, X):
        X_arr = np.asarray(X, dtype=float)
        linear_output = np.dot(X_arr, self.w_) + self.b_
        return np.where(linear_output >= 0.0, 1, -1)