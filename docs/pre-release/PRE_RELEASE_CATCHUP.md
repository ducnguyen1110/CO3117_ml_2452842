# PRE-RELEASE Catch-up (W01-W04)

Written on: 2026-10-03. Length: ~680 words.

## Foundations: baseline pipeline, leakage checklist, model taxonomy

The canonical supervised machine learning workflow follows a disciplined lifecycle: raw signal ingestion, representation construction, model hypothesis selection, empirical risk minimization, hyperparameter calibration, and out-of-sample evaluation.

### Leakage Checklist
Data leakage occurs when target information or test-distribution characteristics inadvertently contaminate the training sequence, generating misleadingly optimistic validation scores:
1. **Preprocessing Leakage:** Feature standardizers, min-max scalers, imputers, and dimensionality reduction projections (e.g., PCA) must strictly compute descriptive parameters ($\mu, \sigma$) from the **training partition only**. Applying transformations across the pooled matrix prior to partitioning leaks test statistics into training space.
2. **Entity / Subject Leakage:** In domain benchmarks such as UCI HAR (Human Activity Recognition), sequential measurements originate from distinct human subjects. Random row-wise shuffling assigns correlated time-series windows from the same subject to both training and test sets. A strict **subject-independent group split** is mandatory to evaluate genuine inductive generalization across unseen individuals.
3. **Sealed Evaluation Population:** The final test set must remain locked throughout exploratory analysis; hyperparameter optimization operates exclusively via cross-validation inside the training population.

### Model Taxonomy
Learning paradigms are broadly classified into:
* **Generative vs. Discriminative:** Generative algorithms model the joint probability $P(X, Y) = P(X\vert{}Y)P(Y)$ to synthesize observations, whereas discriminative algorithms model the conditional boundary $P(Y\vert{}X)$ directly to maximize separation.
* **Parametric vs. Non-parametric:** Parametric models summarize data through a fixed-dimensional parameter vector $\theta$ (e.g., Logistic Regression), whereas non-parametric models expand capacity with sample size $N$ (e.g., Decision Trees, $k$-NN).

---

## One train/validation curve diagnosis

Under squared-error loss, expected test error decomposes into three additive components:
$$\mathbb{E}[\text{Error}] = \text{Bias}^2 + \text{Variance} + \sigma^2$$
where $\sigma^2$ denotes irreducible environmental noise.

A diagnostic inspection of empirical learning curves reveals the underlying statistical balance:
* **High Bias (Underfitting):** Both training loss and validation loss stabilize early at an unacceptably high error plateau. The generalization gap between the two curves is minimal, signaling that the hypothesis class lacks the expressive capacity required to capture functional regularities. Corrective actions: increase model capacity, engineer expressive polynomial/interaction features, or reduce regularization constraints.
* **High Variance (Overfitting):** Training loss decreases continuously toward zero, while validation loss reaches an inflection point and diverges upward, creating an expanding generalization gap. The model memorizes idiosyncratic sample noise rather than structural invariants. Corrective actions: introduce pre-pruning/regularization penalties, acquire additional training instances, or apply dimensionality reduction.

---

## Decision Tree: own impurity/split routine, dissection of a full tree, one stopping/pruning comparison (include continuous and missing attributes)

Decision Trees execute recursive axis-aligned orthogonal partitioning of the input space into hyper-rectangles, making locally constant predictions at leaf nodes.

### Own Impurity & Split Routine
Our implementation in `src/from_scratch/decision_tree_metrics.py` implements Shannon Entropy and Information Gain:
$$H(S) = -\sum_{c \in C} p_c \log_2(p_c), \quad IG(S, A) = H(S) - \sum_{v \in \{L, R\}} \frac{\vert{}S_v\vert{}}{\vert{}S\vert{}} H(S_v)$$
Probabilities are calculated empirically with clipping ($10^{-15}$) to prevent undefined $\log_2(0)$. Splits are formed by maximizing impurity reduction between parent and weighted children subsets.

### Dissection of Continuous and Missing Attributes
* **Continuous Attributes:** Handled by sorting unique continuous feature values in ascending order and evaluating candidate thresholds $T_i = \frac{x_i + x_{i+1}}{2}$ between adjacent instances possessing distinct class labels. The midpoint yielding the maximum Information Gain defines the binary threshold $(x \le T_i)$.
* **Missing Attributes:** Addressed during training by imputing the modal/mean value within the current partition or assigning instances probabilistically across left and right branches proportionally to observed child weights $\frac{\vert{}S_L\vert{}}{\vert{}S\vert{}}$ and $\frac{\vert{}S_R\vert{}}{\vert{}S\vert{}}$.

### Stopping and Pruning Comparison
A validation benchmark on synthetic classification data ($N=1000$, 10 continuous features, 15% label noise) confirms the regularization dynamic:
* **Unconstrained Full Tree (`max_depth=None`):** Splits recursively until terminal nodes are pure ($H=0$). It memorizes sample noise, yielding Train Macro-F1: 1.000 vs. Val Macro-F1: 0.782 (severe overfitting).
* **Pre-pruned Tree (`max_depth=4`, `min_samples_leaf=10`):** Enforces early stopping, yielding Train Macro-F1: 0.875 vs. Val Macro-F1: 0.859, successfully closing the generalization gap.

---

## What the release-day baseline diagnostic showed

The handwritten release-day baseline diagnostic (`exercises/release-baseline-w01-w04.pdf`) verified foundational conceptual fluency under closed-book examination conditions:
1. **Mathematical Precision:** Formulated Shannon Entropy and Information Gain without auxiliary reference material.
2. **Diagnostic Geometry:** Sketched the characteristic U-shaped total error curve, explicitly tracing the inverse relationship between model capacity and error components.
3. **Inductive Limitations:** Clarified that greedy, top-down recursive partitioning cannot guarantee global optimality (e.g., parity/XOR failure modes), underscoring why structural pruning and subject-aware validation protocols are critical for robust out-of-sample deployment.