# Week 10 — Support Vector Machines: Maximum Margin and Soft Margin

## A. Concept Capsule
The linear Support Vector Machine (SVM) finds an optimal separating hyperplane $\mathbf{w}^T \mathbf{x} + b = 0$ that maximizes the geometric margin between classes ($y_i \in \{-1, +1\}$). Under the soft-margin formulation, non-negative slack variables $\xi_i \ge 0$ absorb margin violations and non-separable noise, yielding the primal objective:
$$\min_{\mathbf{w}, b, \boldsymbol{\xi}} \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^N \xi_i \quad \text{s.t.} \quad y_i(\mathbf{w}^T \mathbf{x}_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0$$
Hyperparameter $C > 0$ controls the regularized trade-off between maximizing margin width $\gamma = \frac{2}{\|\mathbf{w}\|_2}$ and penalizing slack boundary violations.

## B. One Derivation or Worked Example
**Geometric Margin Invariance to Weight Rescaling:**
Let an unnormalized hyperplane be $\tilde{\mathbf{w}}^T \mathbf{x} + \tilde{b} = 0$. The perpendicular geometric distance from instance $\mathbf{x}_i$ to this hyperplane is:
$$\gamma_i = \frac{y_i(\tilde{\mathbf{w}}^T \mathbf{x}_i + \tilde{b})}{\|\tilde{\mathbf{w}}\|_2}$$
Multiplying both $\tilde{\mathbf{w}}$ and $\tilde{b}$ by scalar $\kappa > 0$ yields:
$$\gamma_i' = \frac{y_i(\kappa \tilde{\mathbf{w}}^T \mathbf{x}_i + \kappa \tilde{b})}{\|\kappa \tilde{\mathbf{w}}\|_2} = \frac{\kappa \cdot y_i(\tilde{\mathbf{w}}^T \mathbf{x}_i + \tilde{b})}{\kappa \|\tilde{\mathbf{w}}\|_2} = \gamma_i$$
To eliminate this scaling degree of freedom, the canonical margin fixes $\min_i y_i(\mathbf{w}^T \mathbf{x}_i + b) = 1$ for active boundary samples, fixing total margin width to $\frac{2}{\|\mathbf{w}\|_2}$.

## C. Code-to-Theory Trace
* **Scaling Pipeline:** `experiments/part2_post_midterm/w10_svm.py` lines 48–50 fit `StandardScaler` strictly on the training partition to prevent out-of-fold distribution leakage.
* **Dual Box Constraints:** `sklearn.svm.LinearSVC` internally solves the dual coordinate descent problem under box constraints $0 \le \alpha_i \le C$.
* **Convergence Dynamics:** The iteration limit (`max_iter=2000`) in line 79 tracks whether Liblinear satisfies dual coordinate descent optimality tolerances.

## D. One Controlled Experiment
* **Experiment 1 (Scaling Sensitivity at $C=1.0$):**
  * Unscaled Features: Test Macro-F1 = 0.9674, Accuracy = 96.71%, Fit Time = 0.98s.
  * StandardScaler: Test Macro-F1 = 0.9631, Accuracy = 96.27%, Fit Time = 8.22s.
  * *Insight:* Pre-engineered UCI HAR features already inhabit a normalized $[-1, +1]$ interval; zero-mean scaling distorted sparsity and caused an $8.4\times$ training slowdown.
* **Experiment 2 (Regularization Sensitivity across $C$):**
  * $C = 0.01$: Macro-F1 = 0.9591 | Accuracy = 95.79% | Fit Time = 1.37s
  * $C = 0.10$: Macro-F1 = 0.9629 | Accuracy = 96.20% | Fit Time = 1.80s
  * $C = 1.00$: Macro-F1 = 0.9631 | Accuracy = 96.27% | Fit Time = 8.20s
  * $C = 10.0$: Macro-F1 = 0.9592 | Accuracy = 95.89% | Fit Time = 15.81s (Liblinear `ConvergenceWarning`)

## E. Failure / Misconception
* **Optimization Stall at Large $C$:** Setting $C=10.0$ triggered a Liblinear `ConvergenceWarning` at 2000 iterations and dropped Macro-F1 from 0.9631 to 0.9592. Over-penalizing slacks forces the optimizer into ill-conditioned dual coordinate steps while overfitting noisy postural transitions.
* **Non-probabilistic Scores:** The uncalibrated decision value $\mathbf{w}^T \mathbf{x} + b$ denotes geometric distance, not a posterior probability $P(y \mid \mathbf{x})$.

## F. Written-Exam Capsule
Support Vector Machines enforce structural risk minimization by finding the unique hyperplane maximizing geometric margin $\frac{2}{\|\mathbf{w}\|_2}$, bounding model capacity under VC theory. Dual Lagrange multipliers satisfy $\alpha_i [y_i f(\mathbf{x}_i) - 1 + \xi_i] = 0$; safely classified instances outside the margin have $\alpha_i = 0$ and exert zero gradient force, yielding a sparse solution. Parameter $C$ governs the trade-off: large $C$ strictly penalizes slack violations (low bias, high variance, risk of optimization stalls), whereas small $C$ tolerates margin errors to retain wide, noise-robust boundaries.

## G. Reflection
Contrasting unscaled and standardized runs demonstrated that maximum-margin boundaries are sensitive to coordinate transformations; spherical standard scaling is not automatically optimal when raw features already share uniform bounds. In W11, this linear boundary will be mapped into non-linear reproducing kernel Hilbert spaces.

## H. Inquiry Trail
* **Learning Question:** Why does increasing $C$ to 10.0 cause numerical convergence failure and degrade test performance?
* **Pre-AI Attempt Commit:** Verified against handwritten drill commit `[W10][drill] first attempt` (`exercises/w10-first-attempt.pdf`).
* **Verification Source:** Murphy (2022), *Probabilistic Machine Learning: An Introduction*, Section 17.2; scikit-learn LinearSVC documentation.
* **Autonomous Takeaway:** I can independently derive how high $C$ values restrict feasible slack space and explain why uncalibrated margins require strict iteration controls.