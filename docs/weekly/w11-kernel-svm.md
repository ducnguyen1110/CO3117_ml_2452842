# Week 11 — Kernel SVM and Cross-Model Comparison

## A. Concept Capsule
Kernel Support Vector Machines project features $\mathbf{x} \in \mathbb{R}^d$ into an implicit Hilbert space $\mathcal{H}$ via a non-linear map $\phi(\mathbf{x})$. Under Mercer's condition, the dual formulation depends strictly on inner products, evaluated directly via kernel function $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle$:
$$\max_{\boldsymbol{\alpha}} \sum_{i=1}^N \alpha_i - \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j K(\mathbf{x}_i, \mathbf{x}_j) \quad \text{s.t.} \quad 0 \le \alpha_i \le C, \quad \sum_{i=1}^N \alpha_i y_i = 0$$
The decision rule $f(\mathbf{x}) = \text{sign}\left( \sum_{i \in \text{SV}} \alpha_i y_i K(\mathbf{x}_i, \mathbf{x}) + b \right)$ fits non-linear boundaries while preserving a globally convex objective.

## B. One Derivation or Worked Example: Quadratic Kernel Expansion
Let $\mathbf{x} = [x_1, x_2]^T$ and $\mathbf{z} = [z_1, z_2]^T$ with quadratic kernel $K(\mathbf{x}, \mathbf{z}) = (\mathbf{x}^T \mathbf{z} + 1)^2$. Expanding algebraically:
$$K(\mathbf{x}, \mathbf{z}) = (x_1 z_1 + x_2 z_2 + 1)^2 = x_1^2 z_1^2 + x_2^2 z_2^2 + 2 x_1 z_1 x_2 z_2 + 2 x_1 z_1 + 2 x_2 z_2 + 1$$
This equals Euclidean inner product $\langle \phi(\mathbf{x}), \phi(\mathbf{z}) \rangle$ under explicit 6D mapping:
$$\phi(\mathbf{x}) = \begin{bmatrix} x_1^2 & x_2^2 & \sqrt{2}x_1 x_2 & \sqrt{2}x_1 & \sqrt{2}x_2 & 1 \end{bmatrix}^T$$
Direct evaluation takes $O(d)$ operations without constructing 6D coordinates.

## C. Code-to-Theory Trace
* **Gram Matrix Assembly:** `experiments/part2_post_midterm/w11_kernel_svm.py` uses `SVC(kernel='rbf')`, evaluating radial distances $K_{ij} = \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}_j\|_2^2)$.
* **Support Vector Sparsity:** Dual variables are retrieved via `clf.support_vectors_` (retaining 1,930 SVs out of 7,352 instances for RBF $C=10.0$).
* **Latency Scaling:** Linear SVM collapses weights into single vector $\mathbf{w} \in \mathbb{R}^d$ ($0.0014\text{ ms}$), whereas RBF SVM retains support vectors for distance evaluation ($0.2926\text{ ms}$).

## D. One Controlled Experiment
* **Hypothesis:** On 561D UCI HAR features, high dimensionality provides linear separability. Linear SVM will match or exceed RBF SVM performance with faster inference.
* **Empirical Results (UCI HAR Test Split, $N=2,947$):**
  * Linear SVM ($C=1.0$): Macro-F1 = **0.9631** | Acc = **96.27%** | Fit = 8.81s | Latency = 0.0014 ms
  * RBF SVM ($C=1.0$): Macro-F1 = 0.9515 | Acc = 95.22% | Fit = 0.81s | Latency = 0.3693 ms (SVs: 2,334)
  * RBF SVM ($C=10.0$): Macro-F1 = 0.9540 | Acc = 95.49% | Fit = 0.69s | Latency = 0.2926 ms (SVs: 1,930)
  * Perceptron (OvR): Macro-F1 = 0.9435 | Acc = 94.23% | Fit = 0.52s | Latency = 0.0012 ms
  * Logistic Regression: Macro-F1 = 0.9546 | Acc = 95.49% | Fit = 0.47s | Latency = 0.0010 ms
  * MLP (561-32-6): Macro-F1 = 0.9493 | Acc = 94.94% | Fit = 6.11s | Latency = 0.0012 ms
* **Analysis:** Linear SVM obtains best Macro-F1 (0.9631). RBF SVM incurs a $209\times$ latency penalty ($0.2926\text{ ms}$) due to support vector evaluations.

## E. Failure / Misconception
* **Curse of Dimensionality in Kernel Space:** In 561D space, pairwise distances concentrate. RBF SVM suffers from distance concentration, yielding slightly lower accuracy than Linear SVM.
* **Misconception:** Assuming non-linear kernels always outperform linear models. When $d$ is large relative to $N$, data points are already linearly separable.

## F. Written-Exam Capsule
The kernel trick evaluates inner products in high-dimensional spaces without explicit mapping via $K(\mathbf{x}_i, \mathbf{x}_j) = \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle$. Linear SVM condenses parameters into vector $\mathbf{w}$, enabling $O(d)$ inference. RBF SVM requires storing support vectors for pairwise evaluation ($O(N_{\text{SV}} \cdot d)$). Unlike non-convex neural networks, Kernel SVM guarantees global optimality via convex quadratic programming.

## G. Reflection
Linear SVM achieves optimal predictive performance and deployment latency for high-dimensional sensor data. Next week, we explore unsupervised dimensionality reduction using PCA.

## H. Inquiry Trail
* **Learning Question:** Why does Linear SVM run faster and perform better than RBF SVM on 561D features?
* **Pre-AI Attempt Commit:** Verified against `exercises/w11-first-attempt.pdf`.
* **Verification Source:** Murphy (2022), *Probabilistic Machine Learning*, Section 17.3.
* **Autonomous Takeaway:** High feature dimensionality enables linear separation; RBF kernel adds distance evaluation overhead over 1,930 support vectors.