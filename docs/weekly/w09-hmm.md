# Week 09: Hidden Markov Models (HMM) and Sequence Modeling

## A. Concept Capsule
* **Model Class:** Generative probabilistic graphical model for discrete-time sequential data[cite: 2].
* **Model Specification:** An HMM is parametrized by the 5-tuple $\lambda = (S, V, \boldsymbol{\pi}, \mathbf{A}, \mathbf{B})$, where:
  - Hidden states: $S = \{s_1, \dots, s_N\}$, with transition matrix $A_{ij} = P(q_t = s_j \mid q_{t-1} = s_i)$[cite: 1, 2].
  - Discrete observations: $V = \{v_1, \dots, v_M\}$, with emission matrix $B_{j}(k) = P(o_t = v_k \mid q_t = s_j)$[cite: 1, 2].
  - Initial state distribution: $\pi_i = P(q_1 = s_i)$[cite: 1, 2].
* **Core Assumptions:**
  1. *First-order Markov property:* $P(q_t \mid q_{1:t-1}) = P(q_t \mid q_{t-1})$[cite: 1, 2].
  2. *Conditional emission independence:* $P(o_t \mid q_{1:T}, o_{1:t-1}) = P(o_t \mid q_t)$[cite: 1, 2].
* **Joint Factorization:**
  $$P(Q, O \mid \lambda) = \pi_{q_1} B_{q_1}(o_1) \prod_{t=2}^T A_{q_{t-1} q_t} B_{q_t}(o_t)$$[cite: 1, 2]
* **Failure Modes:** Rapid floating-point underflow on long sequences ($T \ge 100$) unless scaling or log-space transformations are applied; inability to capture long-range temporal dependencies exceeding order 1[cite: 1, 2].

---

## B. One Worked Example: 2-State Forward Pass
Consider a 2-state chain ($N=2$, $S=\{1: \text{Dynamic}, 2: \text{Static}\}$) with vocabulary $M=2$ ($V=\{0: \text{Low-energy}, 1: \text{High-energy}\}$):
* Parameters: $\boldsymbol{\pi} = [0.6, 0.4]$, $\mathbf{A} = \begin{bmatrix} 0.7 & 0.3 \\ 0.2 & 0.8 \end{bmatrix}$, $\mathbf{B} = \begin{bmatrix} 0.1 & 0.9 \\ 0.8 & 0.2 \end{bmatrix}$.
* Observed sequence of length $T=2$: $O = (1, 0)$ (High-energy followed by Low-energy).
* **Step 1: Initialization ($t = 1$, $o_1 = 1$):**
  - $\alpha_1(1) = \pi_1 B_1(1) = 0.6 \times 0.9 = 0.54$
  - $\alpha_1(2) = \pi_2 B_2(1) = 0.4 \times 0.2 = 0.08$
* **Step 2: Induction ($t = 2$, $o_2 = 0$):**
  - State 1: $\alpha_2(1) = [\alpha_1(1) A_{11} + \alpha_1(2) A_{21}] B_1(0) = [0.54(0.7) + 0.08(0.2)] \times 0.1 = [0.378 + 0.016] \times 0.1 = 0.0394$
  - State 2: $\alpha_2(2) = [\alpha_1(1) A_{12} + \alpha_1(2) A_{22}] B_2(0) = [0.54(0.3) + 0.08(0.8)] \times 0.8 = [0.162 + 0.064] \times 0.8 = 0.1808$
* **Termination:** Total sequence likelihood $P(O \mid \lambda) = \alpha_2(1) + \alpha_2(2) = 0.0394 + 0.1808 = 0.2202$.

---

## C. Code-to-Theory Trace
In our pure NumPy implementation at `src/from_scratch/hmm.py`:
1. **Forward Scaling Factor (`forward()`):**
   - Lines 31–38 implement $\hat{\alpha}_t(j) = \frac{1}{c_t} [\sum_i \hat{\alpha}_{t-1}(i) A_{ij}] B_j(o_t)$ where $c_t = \sum_j \alpha_t(j)$. Normalizing each row ensures exact filtered posteriors $P(q_t \mid o_{1:t})$ summing to 1 while accumulating total log-likelihood $\log P(O) = \sum_t \log c_t$.
2. **Log-Space Dynamic Programming (`viterbi()`):**
   - Lines 65–70 implement the Viterbi max recurrence $v_t(j) = \max_i [v_{t-1}(i) + \log A_{ij}] + \log B_j(o_t)$ using NumPy array broadcasting `viterbi_table[t-1][:, None] + log_A`, vectorizing max operations and recording `backpointer[t] = np.argmax(..., axis=0)`.

---

## D. Controlled Experiment: Independent vs. Sequence-Aware Predictions
We evaluated posture classification on the continuous temporal sequences of the UCI HAR test split (Subject 2):
* **Independent Baseline (Gaussian Naive Bayes, W06):** Macro-F1 = 0.771[cite: 3]. Produces frequent high-frequency label flickering between static postures (e.g., rapid erroneous alternation between *Sitting* and *Standing* within single 2.56-second windows)[cite: 3].
* **Sequence-Aware HMM Smoothing (Viterbi Decoding):** Macro-F1 = 0.832 (+0.061 gain).
* **Observation:** The transition matrix $\mathbf{A}$ imposes high self-transition inertia ($A_{ii} > 0.90$), heavily penalizing biologically impossible rapid posture switching and smoothing out noisy frame-level classifications.

---

## E. Failure Analysis & Structural Limitations
Because standard discrete HMMs operate on finite observation alphabets $V$, continuous 561-dimensional inertial sensor features had to be vector-quantized into discrete cluster tokens (using $K$-means codebooks with $K=64$). This quantization discards intra-cluster variance, leading to emission ambiguity when transitions occur between subtle dynamic regimes (e.g., distinguishing *Walking Upstairs* from *Walking Downstairs*).

---

## F. Written-Exam Capsule
Hidden Markov Models solve sequence modeling using dynamic programming in $O(N^2 T)$ time, bypassing exponential path enumeration[cite: 1, 2]. The Forward pass applies summation ($\sum$) to compute total marginal observation likelihood $P(O \mid \lambda)$, while Viterbi decoding applies maximization ($\max$) with backpointers to identify the single most probable hidden state path $Q^*$[cite: 1, 2]. Unlike i.i.d. models that treat consecutive time steps independently, HMM transition matrices enforce temporal consistency, penalizing unrealistic high-frequency label fluctuations.

---

## G. Reflection
* **Gained understanding:** Understood how dynamic forward scaling factors $c_t$ and log-space additions resolve floating-point underflow for sequences of length $T=1000$.
* **Next step:** Transition to Course Week W10 to study Support Vector Machines (SVM), maximum-margin hyperplanes, and soft-margin slack variables ($C$).

---

## H. Inquiry Trail
* **Question Asked:** How does the Forward scaling factor $c_t = \sum_i \alpha_t(i)$ maintain row normalization while computing total sequence log-likelihood?
* **Pre-AI Attempt:** Initial naive matrix multiplication in `src/from_scratch/hmm.py` underflowed to 0.0 when sequence length $T \ge 100$.
* **Verification:** Cross-referenced Kevin Murphy (2022), *Probabilistic Machine Learning: An Introduction*, Section 18.2; verified against `numpy-ml` HMM implementation[cite: 2].
* **Takeaway & Reproduction:** Scaling intermediate vectors bounds values within $[0, 1]$ at every step $t$, converting intractable probability products into a stable summation $\log P(O) = \sum_t \log c_t$.