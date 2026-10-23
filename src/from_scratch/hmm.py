"""W09. Hidden Markov model core. Implement AT LEAST ONE of forward and viterbi.

First attempt: Naive dynamic programming implementation before log-space/scaling optimization.
Noticeable bugs/limitations:
1. Direct multiplication in linear space: causes floating-point underflow when T is large (e.g. T = 1000).
2. Missing alpha row-normalization for filtered probabilities P(s_t | o_1..o_t).
3. Viterbi evaluates products instead of log-sums, dropping to zero on longer sequences.
"""
import numpy as np


def forward(pi, A, B, obs):
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    obs = np.asarray(obs, dtype=int)

    T = len(obs)
    N = len(pi)

    alpha = np.zeros((T, N), dtype=float)

    alpha[0] = pi * B[:, obs[0]]

    for t in range(1, T):
        # alpha[t-1] @ A * B[:, obs[t]]
        alpha[t] = np.dot(alpha[t - 1], A) * B[:, obs[t]]

    #
    total_prob = np.sum(alpha[-1])
    loglik = np.log(total_prob)

    return alpha, float(loglik)


def viterbi(pi, A, B, obs):
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    obs = np.asarray(obs, dtype=int)

    T = len(obs)
    N = len(pi)

    viterbi_table = np.zeros((T, N), dtype=float)
    backpointer = np.zeros((T, N), dtype=int)

    
    viterbi_table[0] = pi * B[:, obs[0]]

    for t in range(1, T):
        for j in range(N):
            trans_probs = viterbi_table[t - 1] * A[:, j]
            best_prev = np.argmax(trans_probs)
            viterbi_table[t, j] = trans_probs[best_prev] * B[j, obs[t]]
            backpointer[t, j] = best_prev

    best_last = np.argmax(viterbi_table[-1])
    path = np.zeros(T, dtype=int)
    path[-1] = best_last

    for t in range(T - 2, -1, -1):
        path[t] = backpointer[t + 1, path[t + 1]]


    logprob = np.log(viterbi_table[-1, best_last])

    return path, float(logprob)