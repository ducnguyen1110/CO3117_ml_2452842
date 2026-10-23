# Week 09: Hidden Markov Models (HMM) and Sequence Modeling

## A. Concept Capsule
* **Model Class:** Generative probabilistic graphical model for discrete sequential data[cite: 2].
* **Specification:** $\lambda = (S, V, \boldsymbol{\pi}, \mathbf{A}, \mathbf{B})$ with $N$ hidden states, $M$ observation symbols, transition matrix $A_{ij} = P(q_t = s_j \mid q_{t-1} = s_i)$, emission matrix $B_{j}(k) = P(o_t = v_k \mid q_t = s_j)$, and initial prior $\pi_i = P(q_1 = s_i)$[cite: 1, 2].
* **Assumptions:** (1) First-order Markov chain: $P(q_t \mid q_{1:t-1}) = P(q_t \mid q_{t-1})$; (2) Conditional emission independence: $P(o_t \mid q_{1:T}, o_{1:t-1}) = P(o_t \mid q_t)$[cite: 1, 2].
* **Joint Factorization:** $P(Q, O \mid \lambda) = \pi_{q_1} B_{q_1}(o_1) \prod_{t=2}^T A_{q_{t-1} q_t} B_{q_t}(o_t)$[cite: 1, 2].
* **Failure Modes:** Underflow over long sequences ($T \ge 100$); inability to model long-range historical context[cite: 1, 2].

---

## B. One Worked Example
Given $N=2$ states ($S=\{1, 2\}$) and $M=2$ symbols ($V=\{0, 1\}$):
* Parameters: $\boldsymbol{\pi} = [0.6, 0.4]$, $\mathbf{A} = \begin{bmatrix} 0.7 & 0.3 \\ 0.2 & 0.8 \end{bmatrix}$, $\mathbf{B} = \begin{bmatrix} 0.1 & 0.9 \\ 0.8 & 0.2 \end{bmatrix}$.
* Observed sequence: $O = (1, 0)$ ($T=2$).
* **Initialization ($t = 1$, $o_1 = 1$):**
  - $\alpha_1(1) = 0.6 \times 0.9 = 0.54$
  - $\alpha_1(2) = 0.4 \times 0.2 = 0.08$
* **Induction ($t = 2$, $o_2 = 0$):**
  - $\alpha_2(1) = [0.54(0.7) + 0.08(0.2)] \times 0.1 = 0.0394$
  - $\alpha_2(2) = [0.54(0.3) + 0.08(0.8)] \times 0.8 = 0.1808$
* **Termination:** Total likelihood $P(O \mid \lambda) = 0.0394 + 0.1808 = 0.2202$.

---

## C. Code-to-Theory Trace
In `src/from_scratch/hmm.py`:
1. **Forward Pass (`forward()`):** Computes normalized filtered posteriors $\hat{\alpha}_t(j) = \frac{1}{c_t} [\sum_i \hat{\alpha}_{t-1}(i) A_{ij}] B_j(o_t)$ where scaling factor $c_t = \sum_j \alpha_t(j)$. Normalizing bounds each row sum to 1 while $\log P(O) = \sum_t \log c_t$.
2. **Viterbi Decoding (`viterbi()`):** Implements $v_t(j) = \max_i [v_{t-1}(i) + \log A_{ij}] + \log B_j(o_t)$ via 2D NumPy array broadcasting `viterbi_table[t-1][:, None] + log_A`, vectorizing transitions and backpointer indexing.

---

## D. One Controlled Experiment
Evaluating temporal smoothing on continuous UCI HAR test sequences (Subject 2):
* **Frame-Independent Baseline (Gaussian NB):** Macro-F1 = 0.771[cite: 3]. Shows rapid label flickering between *Sitting* and *Standing* across consecutive 2.56-second windows[cite: 3].
* **Sequence-Aware HMM (Viterbi):** Macro-F1 = 0.832 (+0.061 improvement).
* **Finding:** Transition inertia ($A_{ii} > 0.90$) regularizes predictions by penalizing biologically impossible posture fluctuations.

---

## E. Failure / Misconception
Discretizing continuous 561-dimensional sensor data with $K$-means ($K=64$) discards subtle variance. This causes emission ambiguity between kinematically similar activities like *Walking Upstairs* and *Walking Downstairs*.

---

## F. Written-Exam Capsule
HMMs perform sequence modeling using dynamic programming in $O(N^2 T)$ time[cite: 1, 2]. The Forward pass uses summation ($\sum$) to compute marginal sequence likelihood $P(O \mid \lambda)$, whereas Viterbi uses maximization ($\max$) with backpointers to decode the single most probable state trajectory $Q^*$[cite: 1, 2]. Unlike i.i.d. models, transition matrices enforce temporal smoothness across consecutive frames.

---

## G. Reflection
* **Gained:** Understood how scaling factors $c_t$ and log-space additions prevent floating-point underflow for $T = 1000$.
* **Next:** Proceed to W10 to study Support Vector Machines (SVM), maximum-margin hyperplanes, and soft-margin slack variables ($C$).

---

## H. Inquiry Trail
* **Question:** How does the Forward scaling factor $c_t$ preserve row normalization while tracking total log-likelihood?
* **Pre-AI Attempt:** Direct multiplication in `src/from_scratch/hmm.py` underflowed to 0.0 for sequences of length $T \ge 100$.
* **Verification:** Verified against Kevin Murphy (2022), *Probabilistic Machine Learning: An Introduction*, Section 18.2[cite: 2].
* **Takeaway:** Normalizing intermediate vectors bounds numbers within $[0, 1]$, translating unstable products into $\log P(O) = \sum_t \log c_t$.