# W10 Written Drill Corrections & Self-Review

## (A) SVM vs. Logistic Objective & Loss Dynamics

### 1. Misconceptions & Omissions in First Attempt
* **Loss Behavior at Margin:** In my first attempt, I noted that SVM minimizes hinge loss while Logistic Regression minimizes smooth cross-entropy, but I did not rigorously explain *why* SVM produces a sparse solution. I initially thought points far away still had a tiny regularization impact, overlooking the exact cutoff behavior of hinge loss.
* **Notation Discrepancy:** I initially evaluated cross-entropy using standard binary labels $y \in \{0, 1\}$ with $\ln(1 - \hat{y})$, which made the analytical comparison with SVM's symmetric margin formulation ($y \in \{-1, +1\}$) unclear and disjointed.

### 2. Theoretical Clarification & Rigorous Verification
* **Symmetric Formulation ($y_i \in \{-1, +1\}$):**
  * **SVM (Primal Hinge Form):**
    $$\min_{\mathbf{w}, b} \frac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^N \max\big(0, 1 - y_i(\mathbf{w}^T \mathbf{x}_i + b)\big)$$
  * **Logistic Regression (Negative Log-Likelihood Form):**
    $$\min_{\mathbf{w}, b} \frac{\lambda}{2}\|\mathbf{w}\|_2^2 + \sum_{i=1}^N \ln\big(1 + e^{-y_i(\mathbf{w}^T \mathbf{x}_i + b)}\big)$$

* **Sparse Dual Solution vs. Dense Gradient Field:**
  * **SVM (Zero Loss & Sparsity):** For any sample correctly classified and lying safely on or outside the canonical margin ($y_i f(\mathbf{x}_i) \ge 1$), the hinge loss drops to **exactly zero**. By the Karush-Kuhn-Tucker (KKT) complementarity condition:
    $$\alpha_i \cdot \big[ y_i(\mathbf{w}^T \mathbf{x}_i + b) - 1 + \xi_i \big] = 0$$
    Any point strictly outside the margin ($y_i f(\mathbf{x}_i) > 1$ with $\xi_i = 0$) forces its Lagrange multiplier to $\alpha_i = 0$. Since $\mathbf{w} = \sum_{i \in \text{SV}} \alpha_i y_i \mathbf{x}_i$, safely classified samples exert **zero gradient force** and can be perturbed or removed without altering the decision boundary.
  * **Logistic Regression (Asymptotic Gradient Decay):** The cross-entropy loss function $\ln(1 + e^{-y_i z_i})$ decays asymptotically toward zero as $y_i z_i \to +\infty$, but **never reaches absolute zero**. Its gradient with respect to the pre-activation $z_i$ is $\sigma(z_i) - y_i$ (or $P_i - y_i$). Even extremely confident, correctly classified points retain a non-zero residual gradient, meaning **every training instance continuously influences** the orientation of the separating hyperplane.

### 3. Verification Sources
* Murphy, K. P. (2022). *Probabilistic Machine Learning: An Introduction*, Section 17.2 (Support Vector Machines) and Section 10.2 (Logistic Regression)[cite: 5, 20].
* Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*, Chapter 7 (Sparse Kernel Machines).