"""W09. Hidden Markov model core. Implement AT LEAST ONE of forward and viterbi.

Discrete HMM with N states and M symbols: pi (N,), A (N, N) with A[i, j] = P(s_t+1 = j | s_t = i),
B (N, M) with B[i, k] = P(o_t = k | s_t = i); obs is a sequence of ints in [0, M).
Interface (Appendix A):
    forward(pi, A, B, obs) -> (alpha, loglik)
        alpha (T, N): filtered probabilities P(s_t | o_1..o_t) (each row sums to 1);
        loglik = log P(o_1..o_T). Use scaling or log-space so that T = 1000 does not underflow.
    viterbi(pi, A, B, obs) -> (path, logprob)
        most probable state path (length T, ints) and log P(path, obs).
"""
import numpy as np


def forward(pi, A, B, obs):
    """Computes filtered probabilities alpha and sequence log-likelihood loglik using forward scaling."""
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    obs = np.asarray(obs, dtype=int)

    T = len(obs)
    N = len(pi)

    alpha = np.zeros((T, N), dtype=float)
    loglik = 0.0

    # Step 1: Initialization (t = 0)
    alpha_0 = pi * B[:, obs[0]]
    c_0 = np.sum(alpha_0)

    if c_0 == 0.0:
        return alpha, -np.inf

    alpha[0] = alpha_0 / c_0
    loglik += np.log(c_0)

   
    for t in range(1, T):
        alpha_t = np.dot(alpha[t - 1], A) * B[:, obs[t]]
        c_t = np.sum(alpha_t)

        if c_t == 0.0:
            return alpha, -np.inf

        alpha[t] = alpha_t / c_t
        loglik += np.log(c_t)

    return alpha, float(loglik)


def viterbi(pi, A, B, obs):
    """Computes the most probable hidden state path and log P(path, obs) in log-space."""
    pi = np.asarray(pi, dtype=float)
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    obs = np.asarray(obs, dtype=int)

    T = len(obs)
    N = len(pi)


    eps = 1e-300
    log_pi = np.log(np.maximum(pi, eps))
    log_A = np.log(np.maximum(A, eps))
    log_B = np.log(np.maximum(B, eps))

    viterbi_table = np.zeros((T, N), dtype=float)
    backpointer = np.zeros((T, N), dtype=int)

 
    viterbi_table[0] = log_pi + log_B[:, obs[0]]

   
    for t in range(1, T):
       
        trans_scores = viterbi_table[t - 1][:, np.newaxis] + log_A
        backpointer[t] = np.argmax(trans_scores, axis=0)
        viterbi_table[t] = np.max(trans_scores, axis=0) + log_B[:, obs[t]]


    best_last_state = int(np.argmax(viterbi_table[-1]))
    logprob = float(viterbi_table[-1, best_last_state])

    path = np.zeros(T, dtype=int)
    path[-1] = best_last_state
    for t in range(T - 2, -1, -1):
        path[t] = backpointer[t + 1, path[t + 1]]

    return path, logprob