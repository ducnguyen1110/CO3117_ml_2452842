# Week 09: Hidden Markov Models (HMM) and Sequence Modeling

## A. Concept Capsule
* **Model Class:** Generative probabilistic graphical model for discrete-time sequential data.
* **Specification:** Specified by $\lambda = (S, V, \boldsymbol{\pi}, \mathbf{A}, \mathbf{B})$ with $N$ hidden states, $M$ observation symbols, transition matrix $A_{ij} = P(q_t = s_j \mid q_{t-1} = s_i)$, emission matrix $B_{j}(k) = P(o_t = v_k \mid q_t = s_j)$, and initial distribution $\pi_i = P(q_1 = s_i)$[cite: 1, 2].
* **Assumptions:** (1) First-order Markov property: $P(q_t \mid q_{1:t-1}) = P(q_t \mid q_{t-1})$; (2) Conditional emission independence: $P(o_t \mid q_{1:T}, o_{1:t-1}) = P(o_t \mid q_t)$[cite: 1, 2].
* **Joint Factorization:** $P(Q, O \mid \lambda) = \pi_{q_1} B_{q_1}(o_1) \prod_{t=2}^T A_{q_{t-1} q_t} B_{q_t}(o_t)$[cite: 1, 2].
* **Failure Modes:** Rapid underflow when multiplying small probabilities over long sequences; inability to capture long-range temporal dependencies exceeding order 1[cite: 1, 2].

---

## B. One Worked Example: 2-State Forward Pass
Consider $N=2$ states ($S=\{1, 2\}$) and $M=2$ symbols ($V=\{0, 1\}$):
* Parameters: $\boldsymbol{\pi} = [0.6, 0.4]$, $\mathbf{A} = \begin{bmatrix} 0.7 & 0.3 \\ 0.2 & 0.8 \end{bmatrix}$, $\mathbf{B} = \begin{bmatrix} 0.1 & 0.9 \\ 0.8 & 0.2 \end{bmatrix}$.
* Observed sequence: $O = (1, 0)$ ($T=2$).
* **Initialization ($t = 1$, $o_1 = 1$):**
  - $\alpha_1(1) = \pi_1 B_1(1) = 0.6 \times 0.9 = 0.54$
  - $\alpha_1(2) = \pi_2 B_2(1) = 0.4 \times 0.2 = 0.08$
* **Induction ($t = 2$, $o_2 = 0$):**
  - $\alpha_2(1) = [\alpha_1(1) A_{11} + \alpha_1(2) A_{21}] B_1(0) = [0.54(0.7) + 0.08(0.2)] \times 0.1 = 0.0394$
  - $\alpha_2(2) = [\alpha_1(1) A_{12} + \alpha_1(2) A_{22}] B_2(0) = [0.54(0.3) + 0.08(0.8)] \times 0.8 = 0.1808$
* **Termination:** Likelihood $P(O \mid \lambda) = \alpha_2(1) + \alpha_2(2) = 0.0394 + 0.1808 = 0.2202$.

---

## C. Code-to-Theory Trace
In our NumPy implementation (`src/from_scratch/hmm.py`):
1. **Forward Scaling (`forward()`):** Computes $\hat{\alpha}_t(j) = \frac{1}{c_t} [\sum_i \hat{\alpha}_{t-1}(i) A_{ij}] B_j(o_t)$ where $c_t = \sum_j \alpha_t(j)$. Normalizing each row ensures exact posteriors $P(q_t \mid o_{1:t})$ sum to 1 while $\log P(O) = \sum_t \log c_t$.
2. **Log-Space Dynamic Programming (`viterbi()`):** Implements $v_t(j) = \max_i [v_{t-1}(i) + \log A_{ij}] + \log B_j(o_t)$ via array broadcasting `viterbi_table[t-1][:, None] + log_A`, vectorizing transitions and backpointer tracking.

---

## D. One Controlled Experiment
Evaluating temporal smoothing on continuous UCI HAR activity sequences (Subject 2):
* **Independent Baseline (Gaussian NB, W06):** Macro-F1 = 0.771[cite: 3]. Shows rapid label flickering between static postures (*Sitting* vs *Standing*) across consecutive frames[cite: 3].
* **Sequence-Aware HMM Smoothing (Viterbi):** Macro-F1 = 0.832 (+0.061 improvement).
* **Finding:** Transition inertia ($A_{ii} > 0.90$) penalizes biologically impossible high-frequency posture switches, regularizing noisy predictions.

---

## E. Failure / Misconception
Discretizing continuous 561-dimensional sensor data via $K$-means codebooks ($K=64$) discards subtle intra-cluster kinematic details. This leads to emission ambiguities when distinguishing structurally similar dynamic patterns, such as *Walking Upstairs* versus *Walking Downstairs*.

---

## F. Written-Exam Capsule
HMMs perform sequence modeling using dynamic programming in $O(N^2 T)$ time[cite: 1, 2]. The Forward pass uses summation ($\sum$) to compute total observation likelihood $P(O \mid \lambda)$, while Viterbi decoding uses maximization ($\max$) with backpointers to find the most probable hidden state path $Q^*$[cite: 1, 2]. Unlike i.i.d. classifiers, HMM transition matrices enforce temporal consistency across adjacent time steps.

---

## G. Reflection
* **Gained:** Learned how scaling factors $c_t$ and log-space additions prevent floating-point underflow for $T = 1000$.
* **Next:** Proceed to W10 to study Support Vector Machines (SVM), maximum-margin hyperplanes, and soft-margin slack variables ($C$).

---

## H. Inquiry Trail
* **Question:** How does the Forward scaling factor $c_t$ preserve row normalization while computing sequence log-likelihood?
* **Pre-AI Attempt:** Direct multiplication in `src/from_scratch/hmm.py` underflowed to 0.0 for sequences of length $T \ge 100$.
* **Verification:** Verified via Kevin Murphy (2022), *Probabilistic Machine Learning: An Introduction*, Section 18.2[cite: 2].
* **Takeaway:** Normalizing intermediate vectors bounds values in $[0, 1]$, translating unstable products into $\log P(O) = \sum_t \log c_t$.