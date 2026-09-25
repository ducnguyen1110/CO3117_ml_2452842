# Week 04: Decision Trees, Splitting Criteria, and Pruning

## A. Concept Capsule
* **Model Class:** Non-parametric, recursive hierarchical partitioning model for classification and regression.
* **Core Hypothesis:** Partitions feature space into axis-aligned hyper-rectangles with locally constant predictions at leaf nodes.
* **Splitting Criteria:**
  * Shannon Entropy: $H(y) = -\sum_{c \in C} p_c \log_2(p_c)$
  * Information Gain: $IG(y, y_L, y_R) = H(y) - \left( \frac{\vert{}y_L\vert{}}{\vert{}y\vert{}}H(y_L) + \frac{\vert{}y_R\vert{}}{\vert{}y\vert{}}H(y_R) \right)$
* **Key Assumption:** Axis-aligned splits approximate underlying decision boundaries via step functions; features are evaluated greedily without backtracking.
* **Failure Mode:** Unconstrained trees split until every training instance is isolated, yielding zero training error but severe overfitting to noise.

---

## B. Worked Example: Information Gain Calculation
Consider a binary parent node with 4 positive ($+$) and 4 negative ($-$) samples ($N=8$):
* $H(\text{Parent}) = -(0.5 \log_2 0.5 + 0.5 \log_2 0.5) = 1.0\text{ bit}$.
* A split partitions samples into:
  * Left child: 3 $(+)$, 1 $(-)$ ($N_L = 4$). $H(\text{Left}) = -(0.75 \log_2 0.75 + 0.25 \log_2 0.25) \approx 0.811\text{ bits}$.
  * Right child: 1 $(+)$, 3 $(-)$ ($N_R = 4$). $H(\text{Right}) = -(0.25 \log_2 0.25 + 0.75 \log_2 0.75) \approx 0.811\text{ bits}$.
* Weighted Child Entropy:
  $$H_{\text{children}} = \frac{4}{8}(0.811) + \frac{4}{8}(0.811) = 0.811\text{ bits}$$
* Information Gain:
  $$IG = 1.0 - 0.811 = 0.189\text{ bits}$$

---

## C. Code-to-Theory Trace
In our implementation at `src/from_scratch/decision_tree_metrics.py`:
1. `probabilities = np.clip(probabilities, 1e-15, 1.0)` and `-np.sum(probabilities * np.log2(probabilities))` directly implement $H(y) = -\sum p \log_2 p$ while preventing undefined $\log_2(0)$.
2. The split evaluation:
   `final_gain = parent_entropy - (weight_left * left_entropy + weight_right * right_entropy)`
   directly mirrors the reduction in impurity formula $IG(y, y_L, y_R)$.

---

## D. Controlled Experiment: Full Tree vs. Pruned Tree
Using a validation setup on synthetic classification data ($N=1000$):
* **Unconstrained Full Tree (`max_depth=None`):**
  * Training F1: 1.000
  * Validation F1: 0.6933
  * Observation: High variance, the model memorizes label noise.
* **Pre-pruned Tree (`max_depth=4`, `min_samples_leaf=10`):**
  * Training F1: 0.8200
  * Validation F1: 0.7461
  * Observation: Closes the generalization gap significantly by preventing leaf nodes from fitting isolated outliers.
  * You can see the experiment in `experiments/part1_pre_midterm/w04_decision_tree_exp.py`

---

## E. Failure Analysis & Continuous Attributes
* **Continuous Features:** Handled by sorting unique values and checking midpoints $T_i = \frac{x_i + x_{i+1}}{2}$ between consecutive instances with differing labels as candidate thresholds.
* **Greedy Search Vulnerability:** Greedy top-down induction (ID3/CART) can miss globally optimal trees (e.g., parity/XOR problems where single-feature splits show zero immediate information gain).

---

## F. Written-Exam Capsule
Decision Trees are non-linear models with low inductive bias. Continuous splits are determined by evaluating information gain over sorted adjacent midpoints. Unconstrained trees overfit by recursively splitting until pure leaves are formed. Generalization is achieved through pre-pruning (`max_depth`, `min_samples_split`) or cost-complexity post-pruning ($R_\alpha(T) = R(T) + \alpha \vert{}T\vert{}$).

---

## G. Reflection
* **Gained understanding:** Connected the mathematical formula of entropy directly to array slicing and proportion counts in NumPy.
* **Next focus:** Moving from non-parametric tree boundaries to linear discriminant models and neural units.

---

## H. Inquiry Trail
* **Question Asked:** Why evaluate midpoints of adjacent sorted points rather than all arbitrary values?
* **Verification:** Midpoints between different adjacent classes guarantee maximal boundary margin for any threshold within that interval without adding redundant splits.