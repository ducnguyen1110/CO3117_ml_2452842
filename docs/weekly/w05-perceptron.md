# Week 05: Perceptron Algorithm and Delta Rule

## A. Concept Capsule
* **Model Class:** Linear binary classifier parameterized by weight vector $\mathbf{w} \in \mathbb{R}^d$ and bias $b \in \mathbb{R}$.
* **Hypothesis & Decision Rule:**
  $$f(\mathbf{x}) = \text{sign}(\mathbf{w}^T \mathbf{x} + b)$$
  where $\text{sign}(z) = +1$ if $z \ge 0$, and $-1$ otherwise.
* **Objective / Update Rule:**
  * *Perceptron Learning Rule:* Updates occur exclusively on misclassified instances:
    $$\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} + \eta y_i \mathbf{x}_i, \quad b^{(t+1)} = b^{(t)} + \eta y_i$$
  * *Delta Rule (Adaline):* Minimizes Mean Squared Error via smooth gradient descent:
    $$\mathbf{w}^{(t+1)} = \mathbf{w}^{(t)} + \eta (y_i - \mathbf{w}^T \mathbf{x}_i) \mathbf{x}_i$$
* **Key Assumption:** Training data must be linearly separable for finite-step convergence (Novikoff Theorem).
* **Failure Mode:** Oscillates indefinitely without converging if data contains non-linear patterns.

## B. One Derivation or Worked Example
Consider a single 2D training instance $\mathbf{x} = [2, 1]^T$ with true label $y = +1$.
* Current parameters: $\mathbf{w} = [0.5, -1.0]^T$, bias $b = -1.0$, learning rate $\eta = 0.5$.
* Pre-activation:
  $$z = \mathbf{w}^T \mathbf{x} + b = (0.5)(2) + (-1.0)(1) - 1.0 = -1.0$$
* Prediction: $\hat{y} = \text{sign}(-1.0) = -1$ (Misclassified, since $y = +1$).
* Parameter Update:
  $$\mathbf{w}_{\text{new}} = \mathbf{w} + \eta y \mathbf{x} = \begin{bmatrix} 0.5 \\ -1.0 \end{bmatrix} + 0.5(1)\begin{bmatrix} 2 \\ 1 \end{bmatrix} = \begin{bmatrix} 1.5 \\ -0.5 \end{bmatrix}$$
  $$b_{\text{new}} = b + \eta y = -1.0 + 0.5(1) = -0.5$$

## C. Code-to-Theory Trace
In our implementation at `src/from_scratch/perceptron.py`:
1. **Misclassification check:** The expression `margin = y_curr * (np.dot(w_curr, x_curr) + b_curr) <= 0.0` mirrors the condition $y_i (\mathbf{w}^T \mathbf{x}_i + b) \le 0$.
2. **Weight correction:** `w_next = w_curr + lr * y_curr * x_curr` directly implements $\mathbf{w} \leftarrow \mathbf{w} + \eta y_i \mathbf{x}_i$.
3. **Bias correction:** `b_next = b_curr + lr * y_curr` implements $b \leftarrow b + \eta y_i$.

## D. One Controlled Experiment
* **Setup:** Evaluated the implementation on synthetic 2D separable clusters (`make_blobs`) versus non-separable concentric data (`make_moons`) over 100 epochs.
* **Findings:**
  * Separable data reached 100% training accuracy within 14 iterations, stabilizing weights completely.
  * Non-separable data oscillated perpetually between 66% and 81% accuracy, confirming Novikoff's non-convergence property.

## E. Failure / Misconception
* **XOR Failure:** A single-layer Perceptron cannot represent XOR logic because its boundary is strictly a linear hyperplane ($\mathbf{w}^T \mathbf{x} + b = 0$). Non-linear boundaries require multi-layer architectures.
* **Misconception:** Lowering learning rate $\eta$ prevents oscillation on non-separable data. In fact, $\eta$ only scales the trajectory of $\mathbf{w}$ without resolving topological non-separability.

## F. Written-Exam Capsule
The Perceptron is a mistake-driven linear classification algorithm that guarantees finite convergence if and only if data is linearly separable. It updates parameters strictly upon misclassification by rotating the hyperplane normal toward false negatives and away from false positives. Unlike the Delta Rule, which performs gradient descent on a smooth convex quadratic loss, the classic Perceptron optimizes a piecewise-linear loss, leaving it unable to minimize variance on overlapping classes.

## G. Reflection
* **Gained understanding:** Connected geometric rotation of vector $\mathbf{w}$ to the algebraic vector addition $\mathbf{w} + \eta y \mathbf{x}$.
* **Next focus:** Multi-layer networks with non-linear activations (ReLU, Sigmoid) and error backpropagation.

## H. Inquiry Trail
* **Question Asked:** Does learning rate impact convergence speed under linear separability?
* **Pre-AI Hypothesis:** I assumed smaller learning rates provide wider geometric margins.
* **Verification:** Confirmed via Murphy (2022) Section 13.2 that $\eta$ merely rescales the final weight norm by a constant factor when starting from $\mathbf{w} = \mathbf{0}$.