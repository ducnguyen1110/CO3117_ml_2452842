# W11 Written Drill Corrections & Self-Review

## (A) Kernel Trick & Dual Representation
* **First-Attempt Limitation:** In my initial draft (`w11-first-attempt.pdf`), I described the kernel trick loosely as "a math trick to compute dot products in higher dimensions without finding new coordinates." This intuitive view missed the formal functional analysis formulation.
* **Rigorous Correction & Verification:**
  * **Dual Dependence:** The dual SVM objective function depends strictly on pairwise inner products $\langle \mathbf{x}_i, \mathbf{x}_j \rangle$:
    $$\max_{\boldsymbol{\alpha}} \sum_{i=1}^N \alpha_i - \frac{1}{2} \sum_{i=1}^N \sum_{j=1}^N \alpha_i \alpha_j y_i y_j \langle \phi(\mathbf{x}_i), \phi(\mathbf{x}_j) \rangle$$
  * **Mercer's Condition:** Any symmetric function $K(\mathbf{x}, \mathbf{z})$ that is positive semi-definite satisfies Mercer's theorem, guaranteeing the existence of a mapping $\phi(\mathbf{x})$ into a Reproducing Kernel Hilbert Space (RKHS) $\mathcal{H}$ such that $K(\mathbf{x}, \mathbf{z}) = \langle \phi(\mathbf{x}), \phi(\mathbf{z}) \rangle_{\mathcal{H}}$.
  * **Computational Benefit:** Evaluating $K(\mathbf{x}, \mathbf{z})$ bypasses explicit coordinate expansion, reducing complexity from $O(\dim(\mathcal{H}))$ (which can be infinite) to $O(d)$ in original input space.

---

## (B) Linear vs. RBF Kernel Dynamics
* **First-Attempt Limitation:** I noted that RBF maps into "infinite dimensions" and that $\gamma$ controls boundary curvature, but omitted the mathematical expansion explaining *why* RBF is infinite-dimensional and why inference scales differently.
* **Rigorous Correction & Verification:**
  * **Taylor Series Proof of Infinite Dimensions:** The Gaussian RBF kernel $K(\mathbf{x}, \mathbf{z}) = \exp(-\gamma \|\mathbf{x} - \mathbf{z}\|^2)$ can be unrolled via Taylor expansion of the exponential function:
    $$\exp(2\gamma \mathbf{x}^T \mathbf{z}) = \sum_{k=0}^\infty \frac{(2\gamma)^k (\mathbf{x}^T \mathbf{z})^k}{k!}$$
    This infinite sum of polynomial inner products proves that the implicit feature space $\mathcal{H}$ contains polynomial features of all degrees up to infinity.
  * **Inference Latency Breakdown:**
    - *Linear SVM:* Collapses dual coefficients into an explicit weight vector $\mathbf{w} = \sum_{i \in \text{SV}} \alpha_i y_i \mathbf{x}_i \in \mathbb{R}^d$. Test evaluation requires a single dot product $\mathbf{w}^T \mathbf{x} + b$, yielding $O(d)$ complexity independent of $N_{\text{SV}}$.
    - *RBF SVM:* Cannot collapse parameters into a single vector $\mathbf{w}$ because $\phi(\mathbf{x})$ is infinite-dimensional. The model must retain all support vectors and evaluate $f(\mathbf{x}) = \sum_{i \in \text{SV}} \alpha_i y_i \exp(-\gamma \|\mathbf{x}_i - \mathbf{x}\|^2) + b$, resulting in $O(N_{\text{SV}} \cdot d)$ inference latency.

---

## (C) Kernel SVM vs. Neural Networks (MLP)
* **First-Attempt Limitation:** I stated that SVM is lồi (convex) while MLP is non-convex, but did not contrast representation learning vs. fixed inductive bias.
* **Rigorous Correction & Verification:**
  * **Optimization Surface:** Kernel SVM solves a convex Quadratic Programming (QP) problem under Karush-Kuhn-Tucker (KKT) conditions, guaranteeing a unique global minimum. MLP minimizes non-convex cross-entropy via SGD/Adam, making it prone to local minima and sensitive to random initialization seeds.
  * **Feature Learning:** Kernel SVM uses a fixed, user-defined geometry (governed by $K$ and $\gamma$). MLP performs adaptive feature learning, tuning hidden weights to extract non-linear representations dynamically.
  * **Sample Complexity:** Dual SVM solvers require computing an $N \times N$ Gram matrix ($O(N^2)$ to $O(N^3)$ computational footprint). MLP scales linearly per epoch $O(N)$ with mini-batch updates, handling large-scale streaming data far more effectively.

---

## (D) SVM Advantages over Simple Perceptron
* **First-Attempt Limitation:** I noted that Perceptron finds "any line" whereas SVM finds the "best line with maximum margin", but missed formal VC-dimension error bounds and slack formulation.
* **Rigorous Correction & Verification:**
  * **Maximum Margin Bounds:** While Perceptron terminates at the first separating boundary found, SVM maximizes geometric margin $\gamma = \frac{2}{\|\mathbf{w}\|_2}$, directly minimizing the structural risk bound on generalization error ($R(w) \le R_{\text{emp}}(w) + \tilde{O}(\sqrt{h/N})$).
  * **Convergence on Non-separable Data:** Perceptron cycles infinitely without converging when data overlap. Soft-margin SVM introduces slack variables $\xi_i \ge 0$ penalised by parameter $C$ ($\min \frac{1}{2}\|\mathbf{w}\|^2 + C \sum \xi_i$), ensuring mathematical convergence and robustness to noise.

---

## Verification Sources
* Murphy, K. P. (2022). *Probabilistic Machine Learning: An Introduction*, Section 17.3 (Kernel methods) and Section 17.4 (Support Vector Machines).
* Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, Chapter 7 (Sparse Kernel Machines).