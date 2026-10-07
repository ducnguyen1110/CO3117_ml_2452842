# W06 Written Drill Corrections & Self-Review

## (A) Bayes Theorem & Component Roles
* **Derivation Check:** Product rule $P(y, \mathbf{x}) = P(y \mid \mathbf{x}) P(\mathbf{x}) = P(\mathbf{x} \mid y) P(y)$. Dividing by evidence $P(\mathbf{x}) = \sum_c P(y=c) P(\mathbf{x} \mid y=c)$ confirms the exact formulation.
* **MAP Simplification:** Verified that evidence $P(\mathbf{x})$ is invariant across candidate classes $y$, justifying dropping the denominator during $\arg\max_y [P(y) P(\mathbf{x} \mid y)]$.

## (B) Conditional Independence & Complexity Trade-off
* **Factorization:** $P(\mathbf{x} \mid y) = \prod_{j=1}^D P(x_j \mid y)$.
* **Complexity Reduction:** Confirmed reduction from exponential parameter count $O(C \cdot V^D)$ to linear $O(C \cdot D \cdot V)$.
* **Overconfidence Phenomenon:** Verified that correlated features cause double-counting of evidence, pushing posterior probabilities toward extreme values ($0$ or $1$) while generally preserving correct class rankings.

## (C) Smoothing & Variance Handling
* **Discrete (Laplace):** Confirmed formula $\hat{P}(x_j = v \mid y) = \frac{\text{count}(x_j=v, y) + \alpha}{\text{count}(y) + \alpha K_j}$. Multiplying $\alpha$ by the alphabet size $K_j$ in the denominator is necessary to preserve the probability sum $\sum_v \hat{P} = 1$.
* **Continuous (Gaussian NB):** Confirmed addition of variance floor $\epsilon = \alpha \cdot \max(\sigma^2)$ to prevent division by zero in the exponent denominator and singularity in normal density evaluation.

## (D) Generative vs. Discriminative Reasoning
* **Core Distinction:** Naive Bayes models the joint distribution $P(\mathbf{x}, y) = P(y) P(\mathbf{x} \mid y)$ (generative), whereas discriminative models (Logistic Regression, SVM) directly model $P(y \mid \mathbf{x})$ or the decision boundary.
* **Capabilities:** Generative formulation enables synthetic data sampling and principled handling of missing feature dimensions through marginalization.