"""W04. Multilayer perceptron with an explicit forward and backward pass.

Interface (Appendix A). params is a dict {"W1", "b1", ..., "WL", "bL"}; W_l has shape
(n_in, n_out). The output layer is softmax; the loss is mean cross-entropy. The hidden
activation is your choice (state it in MODEL_LOG.md).
    init_params(sizes, seed) -> params       sizes = [d, h1, ..., K]
    forward(params, X) -> (P, cache)          P has shape (n, K), rows sum to 1
    loss(params, X, Y) -> float                Y is one-hot (n, K); mean cross-entropy
    backward(params, cache, Y) -> grads       same keys and shapes as params, gradient of loss
"""
import numpy as np


def init_params(sizes, seed=0):
    rng = np.random.default_rng(seed)
    params = {}
    L = len(sizes) - 1
    for l in range(1, L + 1):
        n_in = sizes[l - 1]
        n_out = sizes[l]
       
        scale = np.sqrt(2.0 / (n_in + n_out))
        params[f"W{l}"] = rng.normal(0.0, scale, size=(n_in, n_out))
        params[f"b{l}"] = np.zeros(n_out, dtype=float)
    return params


def softmax(z):
    shift_z = z - np.max(z, axis=-1, keepdims=True)
    exp_z = np.exp(shift_z)
    return exp_z / np.sum(exp_z, axis=-1, keepdims=True)


def forward(params, X):
    L = len([k for k in params if k.startswith("W")])
    cache = {"A0": np.asarray(X, dtype=float)}

    
    for l in range(1, L):
        W = params[f"W{l}"]
        b = params[f"b{l}"]
        A_prev = cache[f"A{l-1}"]
        Z = A_prev @ W + b
        cache[f"Z{l}"] = Z
        cache[f"A{l}"] = np.tanh(Z)

    # Tang dau ra (Softmax)
    W_out = params[f"W{L}"]
    b_out = params[f"b{L}"]
    Z_out = cache[f"A{L-1}"] @ W_out + b_out
    cache[f"Z{L}"] = Z_out
    P = softmax(Z_out)
    cache[f"A{L}"] = P

    return P, cache


def loss(params, X, Y):
    P, _ = forward(params, X)
    N = X.shape[0]
    eps = 1e-15
    P_safe = np.clip(P, eps, 1.0 - eps)

    return -float(np.sum(Y * np.log(P_safe)) / N)


def backward(params, cache, Y):
    grads = {}
    L = len([k for k in params if k.startswith("W")])
    N = Y.shape[0]


    P = cache[f"A{L}"]
    dZ = (P - Y) / N

    for l in range(L, 0, -1):
        A_prev = cache[f"A{l-1}"]
        grads[f"W{l}"] = A_prev.T @ dZ
        grads[f"b{l}"] = np.sum(dZ, axis=0)

        if l > 1:
            dA = dZ @ params[f"W{l}"].T
           
            A_curr = cache[f"A{l-1}"]
            dZ = dA * (1.0 - A_curr ** 2)

    return grads