# Week 11 — Kernel SVM and Cross-Model Comparison

## A. Concept Capsule
Kernel Support Vector Machines project input vectors $\mathbf{x} \in \mathbb{R}^d$ into an implicit Reproducing Kernel Hilbert Space $\mathcal{H}$ via a non-linear mapping $\phi(\mathbf{x})$. Under Mercer's condition, the dual objective function depends strictly on pairwise inner products evaluated directly via a kernel function $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle_{\mathcal{H}}$:
$$\max_{\boldsymbol{\alpha}} \sum_{i=1}^N \alpha_i - \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j) \quad \text{s.t.} \quad 0 \le \alpha_i \le C, \quad \sum_{i=1}^N \alpha_i y_i = 0$$
The final decision rule $f(\mathbf{x}) = \text{sign}\left( \sum_{i \in \text{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b \right)$ forms complex non-linear boundaries while maintaining a globally convex optimization formulation.

## B. One Derivation or Worked Example: Quadratic Kernel Expansion
Let $\mathbf{x} = [x_1, x_2]^T$ and $\mathbf{z} = [z_1, z_2]^T$ with an inhomogeneous quadratic kernel $K(\mathbf{x}, \mathbf{z}) = (\mathbf{x}^T \mathbf{z} + 1)^2$. Expanding the term algebraically:
$$K(\mathbf{x}, \mathbf{z}) = (x_1 z_1 + x_2 z_2 + 1)^2 = x_1^2 z_1^2 + x_2^2 z_2^2 + 2 x_1 z_1 x_2 z_2 + 2 x_1 z_1 + 2 x_2 z_2 + 1$$
This is equivalent to the Euclidean inner product $\langle \phi(\mathbf{x}), \phi(\mathbf{z}) \rangle$ under explicit 6D mapping:
$$\phi(\mathbf{x}) = \begin{bmatrix} x_1^2 & x_2^2 & \sqrt{2}x_1 x_2 & \sqrt{2}x_1 & \sqrt{2}x_2 & 1 \end{bmatrix}^T$$
Evaluating $K(\mathbf{x}, \mathbf{z})$ takes $O(d)$ operations in input space rather than explicitly projecting coordinates into $\mathbb{R}^6$.

## C. Code-to-Theory Trace
* **Gram Matrix Assembly:** `experiments/part2_post_midterm/w11_kernel_svm.py` uses `SVC(kernel='rbf', gamma='scale')`, evaluating radial distances $K_{ij} = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|_2^2)$.
* **Support Vector Sparsity:** Dual coefficients are tracked via `clf.support_vectors_` (retaining 1,930 SVs out of 7,352 instances for RBF $C=10.0$), confirming dual sparsity.
* **Latency Scaling:** Linear SVM collapses weights into an explicit vector $\mathbf{w} \in \mathbb{R}^d$ ($0.0014\text{ ms}$), while RBF SVM retains support vectors for pairwise evaluation ($0.2926\text{--}0.3693\text{ ms}$).

## D. One Controlled Experiment
* **Hypothesis:** On the 561-dimensional UCI HAR dataset, high intrinsic feature dimensionality provides strong linear separability. Linear SVM will outperform RBF SVM while running orders-of-magnitude faster.
* **Empirical Results (UCI HAR Test Split, $N=2,947$):**
  * Linear SVM ($C=1.0$): Macro-F1 = **0.9631** | Accuracy = **96.27%** | Fit = 8.81s | Latency = 0.0014 ms
  * RBF SVM ($C=1.0, \text{scale}$): Macro-F1 = 0.9515 | Accuracy = 95.22% | Fit = 0.81s | Latency = 0.3693 ms (SVs: 2,334)
  * RBF SVM ($C=10.0, \text{scale}$): Macro-F1 = 0.9540 | Accuracy = 95.49% | Fit = 0.69s | Latency = 0.2926 ms (SVs: 1,930)
  * Perceptron (OvR): Macro-F1 = 0.9435 | Accuracy = 94.23% | Fit = 0.52s | Latency = 0.0012 ms
  * Logistic Regression: Macro-F1 = 0.9546 | Accuracy = 95.49% | Fit = 0.47s | Latency = 0.0010 ms
  * MLP (561-32-6): Macro-F1 = 0.9493 | Accuracy = 94.94% | Fit = 6.11s | Latency = 0.0012 ms
* **Analysis:** Linear SVM achieves the highest Macro-F1 (0.9631). RBF SVM incurs a $209\times$ latency penalty ($0.2926\text{ ms}$ vs $0.0014\text{ ms}$) without performance gain.

## E. Failure / Misconception
* **Curse of Dimensionality in Kernel Space:** In high-dimensional spaces ($d=561$), Euclidean distances concentrate, making radial kernels sensitive to bandwidth scaling. RBF SVM suffers from distance concentration, yielding lower Macro-F1 (0.9540) than Linear SVM (0.9631).
* **Misconception:** Assuming non-linear kernels are always superior to linear models. When $d$ is large relative to $N$, data points are already well-separated by hyperplanes.

## F. Written-Exam Capsule
The kernel trick computes inner products in high-dimensional Hilbert spaces without explicit mapping by substituting $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle$ into the dual objective. Linear SVM condenses weights into a single vector $\mathbf{w} = \sum \alpha_i y_i \mathbf{x}_i$, enabling $O(d)$ inference. Conversely, RBF SVM maps into infinite dimensions and evaluates distances against all stored support vectors ($O(N_{\text{SV}} \cdot d)$). Unlike neural networks optimizing non-convex surfaces, Kernel SVM solves a convex quadratic program, guaranteeing global optimality.

## G. Reflection
Linear SVM delivers the best trade-off between predictive accuracy and deployment speed for high-dimensional sensor features. Next week, we investigate unsupervised dimensionality reduction via PCA to eliminate feature collinearity.

## H. Inquiry Trail
* **Learning Question:** Why did Linear SVM outperform RBF SVM while executing inference $200\times$ faster?
* **Pre-AI Attempt Commit:** Verified against handwritten drill scan `exercises/w11-first-attempt.pdf`.
* **Verification Source:** Murphy (2022), *Probabilistic Machine Learning*, Section 17.3; Müller & Guido (2017), Chapter 2.
* **Autonomous Takeaway:** In 561D space, linear hyperplanes provide optimal margin separation; RBF suffers from Euclidean distance concentration and requires storing 1,930 support vectors.