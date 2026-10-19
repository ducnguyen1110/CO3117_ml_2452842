# Course Week W08: Midterm Preparation, Exam Synthesis & Reflection

* **Student Name:** Bùi Đức Nguyên
* **Student ID:** 2452842
* **Course:** CO3117 - Machine Learning (Semester 261)
* **Date:** 2026-10-19
* **Checkpoint Tag:** `w08-midterm`
* **Dataset & Task:** UCI HAR (6-class activity classification, 561 features)

---

### A. Concept Capsule
Week W08 marks the protected Midterm window. The theoretical scope synthesizes Chapters 1 through 6:
* **Foundations & Generalization:** Bias-Variance trade-off ($\mathbb{E}[(y - \hat{f})^2] = \text{Bias}^2 + \text{Var} + \sigma^2$), leakage prevention (strict subject-independent splits), and macro-averaged metrics for imbalanced classes.
* **Discriminative Non-probabilistic Models:** Decision Trees (Entropy/Gini impurity and cost-complexity pruning), Perceptron (linear separability limits and margin updates), and Multilayer Perceptrons (MLP with backpropagation via chain rule).
* **Generative & Probabilistic Models:** Naive Bayes with conditional independence assumptions ($P(Y \mid \mathbf{x}) \propto P(Y) \prod_j P(x_j \mid Y)$) and Bayesian Networks factorized via Directed Acyclic Graphs (DAGs).
* **Heuristic Optimization:** Genetic Algorithms (chromosome representation, fitness, selection, crossover, mutation).

---

### B. One Derivation or Worked Example: Cross-Entropy & Sigmoid Gradient Cancellation
A crucial written-exam derivation is the gradient of Binary Cross-Entropy loss $\mathcal{L} = - [y \ln \hat{y} + (1 - y) \ln (1 - \hat{y})]$ with respect to pre-activation $z$, where $\hat{y} = \sigma(z) = \frac{1}{1 + e^{-z}}$.
Applying the chain rule:
$$\frac{\partial \mathcal{L}}{\partial z} = \frac{\partial \mathcal{L}}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial z}$$
1. Loss derivative:
   $$\frac{\partial \mathcal{L}}{\partial \hat{y}} = -\frac{y}{\hat{y}} + \frac{1 - y}{1 - \hat{y}} = \frac{\hat{y} - y}{\hat{y}(1 - \hat{y})}$$
2. Sigmoid activation derivative:
   $$\frac{\partial \hat{y}}{\partial z} = \sigma(z)(1 - \sigma(z)) = \hat{y}(1 - \hat{y})$$
3. Multiplying both yields an exact algebraic cancellation:
   $$\frac{\partial \mathcal{L}}{\partial z} = \frac{\hat{y} - y}{\hat{y}(1 - \hat{y})} \cdot \hat{y}(1 - \hat{y}) = \hat{y} - y$$
This elegant cancellation eliminates vanishing/exploding gradients at the activation boundary during backpropagation.

---

### C. Code-to-Theory Trace
* **MLP Output Delta (`src/from_scratch/mlp.py`):**
  Lines 74–76 implement the vector form `delta = probs - y_one_hot`, directly realizing $\hat{y} - y$ from the cancellation derivation above.
* **Continuous Midpoint Split (`src/from_scratch/tree_split.py`):**
  Lines 32–40 implement sorting and candidate threshold evaluation $T_i = (x_i + x_{i+1})/2$ between differing labels, connecting Chapter 2 theory with empirical split decisions.

---

### D. One Controlled Experiment (Part I Synthesis)
Evaluating model capacity and inductive bias across our 2,947 sealed test instances under the frozen protocol:
* **Gaussian Naive Bayes (Depth-A):** 77.03% Accuracy, Macro-F1: 0.7672 (High bias due to strong independence assumption across 561 correlated kinematic signals).
* **Pruned Decision Tree (Depth-B):** 85.34% Accuracy, Macro-F1: 0.8487 (Controls high variance of unpruned tree 86.12% / 163 leaves).
* **Perceptron OvR (Depth-A):** 89.45% Accuracy, Macro-F1: 0.8915 (Linear hyperplanes establish a strong baseline).
* **2-Layer MLP (Depth-A):** **95.01% Accuracy, Macro-F1: 0.9493** (Non-linear representations capture complex tri-axial sensor correlations effectively).

---

### E. Failure / Misconception: The Collider Paradox (Explaining Away)
In graphical models, observing an intermediate node in a chain ($A \to B \to C$) or fork ($A \leftarrow B \to C$) **blocks** the path (d-separates $A$ and $C$). 
Conversely, for a collider / V-structure ($A \to B \leftarrow C$), $A$ and $C$ are marginally independent ($A \perp C$). However, conditioning on $B$ (or any of its descendants) **opens** the path, inducing conditional dependence ($A \not\perp C \mid B$). Confusing colliders with non-colliders in d-separation proofs was a common pitfall identified in the mock rehearsal.

---

### F. Written-Exam Capsule
Under closed-book conditions without code: The fundamental difference between Generative (Naive Bayes) and Discriminative (Logistic Regression/Perceptron/MLP) classifiers lies in their modeling target. Generative models estimate the full joint distribution $P(X, Y) = P(X \mid Y)P(Y)$ and apply Bayes' theorem to compute posteriors; they converge faster with fewer training instances ($\mathcal{O}(\log d)$) but suffer higher asymptotic error when feature independence is violated. Discriminative models directly optimize the conditional probability $P(Y \mid X)$ or class boundary; they make fewer distributional assumptions, converge at $\mathcal{O}(d)$, and achieve superior predictive calibration on correlated continuous datasets.

---

### G. Reflection
Through the timed mock midterm rehearsal and Part I consolidation, I verified my ability to implement and benchmark core algorithms (Perceptron, MLP, Naive Bayes) from scratch in pure NumPy. However, the diagnostic rehearsal highlighted two critical execution gaps:
1. **Pacing:** Spending excessive time on manual floating-point arithmetic early in the test causes time exhaustion on graphical models.
2. **Derivation Rigor:** Algebraic cancellation steps must be stated explicitly. For Part II, I will prioritize written proofs and graphical inference before complex numerical computation.

---

### H. Inquiry Trail
* **Learning Question:** How to mathematically formalize why conditioning on a collider induces dependence between two independent hypotheses?
* **Pre-AI Attempt:** Drafted three-node graphical path diagrams in `exercises/w07-first-attempt.pdf`.
* **AI Interaction:** Consulted Gemini for Socratic counterexamples regarding the explaining-away phenomenon in Bayesian Networks.
* **Authoritative Source:** Cross-referenced Daphne Koller & Nir Friedman (2009), *Probabilistic Graphical Models*, Chapter 3.
* **Takeaway & Reproduction:** Formalized the complete d-separation active-path criteria in `exercises/w07-corrections.md` and reproduced the proof under closed-book conditions.