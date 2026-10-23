# W09 Written Drill Corrections & Self-Review

## (A) HMM Components & Joint Factorization
* **Core Verification:**
  Confirmed the 5-tuple specification $\lambda = (S, V, A, B, \pi)$, where $A$ denotes the transition probability matrix ($a_{ij} = P(q_t = s_j \mid q_{t-1} = s_i)$), $B$ represents the emission matrix ($b_j(k) = P(o_t = v_k \mid q_t = s_j)$), and $\pi$ is the initial state distribution.
* **Assumption Audit:**
  - *First-order Markov assumption:* Current hidden state depends strictly on the immediate predecessor ($P(q_t \mid q_{1:t-1}) = P(q_t \mid q_{t-1})$).
  - *Conditional independence of emissions:* Current observation depends exclusively on current hidden state ($P(o_t \mid q_{1:T}, o_{1:t-1}) = P(o_t \mid q_t)$).
* **Joint Likelihood:**
  $$P(Q, O \mid \lambda) = \pi_{q_1} b_{q_1}(o_1) \prod_{t=2}^T a_{q_{t-1} q_t} b_{q_t}(o_t)$$

---

## (B) Forward Recursion Steps
* **Forward Variable Definition:**
  $\alpha_t(i) = P(o_1, \dots, o_t, q_t = s_i \mid \lambda)$, representing the joint probability of observing the prefix sequence up to $t$ and ending in state $s_i$.
* **Recursive Structure:**
  1. *Initialization ($t = 1$):* $\alpha_1(i) = \pi_i b_i(o_1)$.
  2. *Induction ($t = 2 \dots T$):* $\alpha_t(j) = \left[ \sum_{i=1}^N \alpha_{t-1}(i) a_{ij} \right] b_j(o_t)$.
  3. *Termination:* $P(O \mid \lambda) = \sum_{i=1}^N \alpha_T(i)$.
* **Algorithmic Insight:**
  Dynamic programming bypasses the exponential complexity of enumerating all $N^T$ paths, bringing evaluation down to $O(N^2 T)$.
* **Numerical Underflow Note:**
  For extended sequences ($T \ge 100$), recursive multiplication leads to underflow. Resolved by normalizing $\hat{\alpha}_t(i) = \alpha_t(i) / c_t$ where $c_t = \sum_i \alpha_t(i)$, accumulating total likelihood as $\log P(O \mid \lambda) = \sum_t \log c_t$.

---

## (C) Viterbi Decoding Dynamic Programming
* **Objective:**
  Find the single best state sequence: $Q^* = \arg\max_Q P(Q \mid O, \lambda) = \arg\max_Q P(Q, O \mid \lambda)$.
* **Comparison with Forward Pass:**
  - Forward uses summation ($\sum$) to marginalize over all paths (calculating total evidence likelihood).
  - Viterbi uses maximization ($\max$) to isolate the optimal path.
* **DP Recurrence & Backpointer Tracking:**
  - *Score:* $v_t(j) = \max_{1 \le i \le N} [v_{t-1}(i) a_{ij}] \cdot b_j(o_t)$.
  - *Backpointer:* $\psi_t(j) = \arg\max_{1 \le i \le N} [v_{t-1}(i) a_{ij}]$.
  - *Backtracking:* Identify $q_T^* = \arg\max_i v_T(i)$ and trace backwards $q_t^* = \psi_{t+1}(q_{t+1}^*)$.
* **Numerical Underflow Note:**
  Implemented in log-space ($\max [\log v_{t-1} + \log a] + \log b$) to avoid floating-point underflow on long sequences.