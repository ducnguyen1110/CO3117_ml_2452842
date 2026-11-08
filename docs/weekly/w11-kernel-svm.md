# Week 11 — Kernel SVM and Cross-Model Comparison

## A. Concept Capsule
Kernel Support Vector Machines project input features $\mathbf{x} \in \mathbb{R}^d$ into an implicit Reproducing Kernel Hilbert Space (RKHS) $\mathcal{H}$ via mapping $\phi(\mathbf{x})$. Under Mercer's condition, the dual quadratic program depends exclusively on pairwise inner products, computed directly via kernel function $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle_{\mathcal{H}}$:
$$\max_{\boldsymbol{\alpha}} \sum_{i=1}^N \alpha_i - \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j) \quad \text{s.t.} \quad 0 \le \alpha_i \le C, \quad \sum_{i=1}^N \alpha_i y_i = 0$$
The resulting decision function $f(\mathbf{x}) = \text{sign}\left( \sum_{i \in \text{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b \right)$ produces non-linear decision boundaries without ever materializing coordinates in $\mathcal{H}$[cite: 1, 2].

## B. One Derivation or Worked Example: Quadratic Kernel Feature Expansion
Let $\mathbf{x} = [x_1, x_2]^T$ and $\mathbf{z} = [z_1, z_2]^T$ in $\mathbb{R}^2$ with inhomogeneous quadratic kernel $K(\mathbf{x}, \mathbf{z}) = (\mathbf{x}^T \mathbf{z} + 1)^2$[cite: 1, 2]. Expanding the polynomial:
$$K(\mathbf{x}, \mathbf{z}) = (x_1 z_1 + x_2 z_2 + 1)^2 = x_1^2 z_1^2 + x_2^2 z_2^2 + 2 x_1 z_1 x_2 z_2 + 2 x_1 z_1 + 2 x_2 z_2 + 1$$
This is algebraically identical to the Euclidean inner product $\langle \phi(\mathbf{x}), \phi(\mathbf{z}) \rangle$ under explicit 6-dimensional mapping:
$$\phi(\mathbf{x}) = \begin{bmatrix} x_1^2 & x_2^2 & \sqrt{2}x_1 x_2 & \sqrt{2}x_1 & \sqrt{2}x_2 & 1 \end{bmatrix}^T$$
Evaluating $K(\mathbf{x}, \mathbf{z})$ takes $O(d)$ operations in input space rather than computing 6D coordinate projections[cite: 1, 2].

## C. Code-to-Theory Trace
* **Kernel Evaluation:** `experiments/part2_post_midterm/w11_kernel_svm.py` uses `sklearn.svm.SVC(kernel='rbf', gamma='scale')`, which calls LIBSVM to evaluate radial distances $K_{ij} = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|_2^2)$[cite: 1, 2].
* **Support Vector Retention:** Active dual variables are tracked via `clf.support_vectors_` (identifying 2,334 and 1,930 SVs out of 7,352 instances), verifying dual sparsity[cite: 1, 2].
* **Latency Scaling:** Profiling test latency demonstrates that Linear SVM collapses weights into a single vector $\mathbf{w} \in \mathbb{R}^d$ ($0.0014\text{ ms}$), whereas RBF SVM retains support vectors for distance evaluations ($0.29\text{--}0.37\text{ ms}$)[cite: 1, 2].

## D. One Controlled Experiment
* **Hypothesis:** On the 561-dimensional UCI HAR dataset, high intrinsic dimensionality provides strong linear separability[cite: 1, 2]. Linear SVM will outperform RBF SVM due to resistance to feature-space distance distortion, while offering orders-of-magnitude faster inference[cite: 1, 2].
* **Experiment 1 (Linear vs. RBF SVM on 2,947 Test Instances):**
  * Linear SVM ($C=1.0$): Macro-F1 = **0.9631** | Accuracy = **96.27%** | Fit = 8.81s | Latency = 0.0014 ms
  * RBF SVM ($C=1.0, \text{scale}$): Macro-F1 = 0.9515 | Accuracy = 95.22% | Fit = 0.81s | Latency = 0.3693 ms (SVs: 2,334)
  * RBF SVM ($C=10.0, \text{scale}$): Macro-F1 = 0.9540 | Accuracy = 95.49% | Fit = 0.69s | Latency = 0.2926 ms (SVs: 1,930)
* **Experiment 2 (Cross-Model Benchmark under Frozen Protocol):**
  * Perceptron (OvR): Macro-F1 = 0.9435 | Accuracy = 94.23% | Fit = 0.52s | Latency = 0.0012 ms
  * Logistic Regression: Macro-F1 = 0.9546 | Accuracy = 95.49% | Fit = 0.47s | Latency = 0.0010 ms
  * Linear SVM: Macro-F1 = **0.9631** | Accuracy = **96.27%** | Fit = 12.53s | Latency = 0.0014 ms
  * RBF SVM ($C=10.0$): Macro-F1 = 0.9540 | Accuracy = 95.49% | Fit = 1.43s | Latency = 0.3265 ms
  * MLP (561-32-6): Macro-F1 = 0.9493 | Accuracy = 94.94% | Fit = 6.11s | Latency = 0.0012 ms
* **Analysis:** Linear SVM achieves the highest generalization score (0.9631 Macro-F1). RBF SVM incurs a $233\times$ inference latency penalty ($0.3265\text{ ms}$ vs $0.0014\text{ ms}$) without any accuracy gain.

## E. Failure / Misconception
* **Curse of Dimensionality in Kernel Space:** In a 561-dimensional feature space, pairwise Euclidean distances concentrate, making radial kernels sensitive to bandwidth scaling. RBF SVM suffers from distance concentration, yielding slightly lower Macro-F1 (0.9540) than a simple Linear SVM (0.9631).
* **Misconception:** Assuming non-linear kernel models always outperform linear models. When $d=561$ is large, data points are already well-separated by hyperplanes; non-linear projection risks overfitting local noise and drastically slows down inference.

## F. Written-Exam Capsule
The kernel trick avoids explicit coordinate transformations in high-dimensional Hilbert spaces by substituting $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle$ into the dual objective[cite: 1, 2]. Linear SVM condenses learned weights into an explicit vector $\mathbf{w} = \sum \alpha_i y_i \mathbf{x}_i$, enabling $O(d)$ inference[cite: 1, 2]. In contrast, RBF SVM maps into infinite dimensions and must evaluate kernel distances against all stored support vectors ($O(N_{\text{SV}} \cdot d)$)[cite: 1, 2]. Unlike neural networks optimizing non-convex surfaces via gradient descent, Kernel SVM solves a convex quadratic program, guaranteeing global optimality[cite: 1, 2].

## G. Reflection
The empirical benchmark revealed that Linear SVM provides the best trade-off between predictive accuracy and deployment speed for high-dimensional sensor data[cite: 1, 2]. In W12, we investigate unsupervised dimensionality reduction via PCA to eliminate sensor collinearity and address the curse of dimensionality[cite: 2, 3].

## H. Inquiry Trail
* **Learning Question:** Why did Linear SVM outperform RBF SVM on the UCI HAR benchmark while executing inference $230\times$ faster?[cite: 1, 2]
* **Pre-AI Attempt Commit:** Verified against handwritten drill scan `exercises/w11-first-attempt.pdf`[cite: 1, 2].
* **Verification Source:** Murphy (2022), *Probabilistic Machine Learning*, Section 17.3; Müller & Guido (2017), Chapter 2[cite: 1, 3].
* **Autonomous Takeaway:** In 561-dimensional space, linear boundaries are expressive enough; RBF suffers from Euclidean distance concentration and requires storing 1,930 support vectors for inference[cite: 1, 2].