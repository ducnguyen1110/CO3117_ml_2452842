# Week 07: Bayesian Networks, d-separation, and Tree-Augmented Naive Bayes (TAN)

## A. Concept Capsule
* **Model Class:** Directed Probabilistic Graphical Model (DAG) / Generative parametric classifier.
* **Factorization Rule:** Encodes the joint probability distribution over attributes by exploiting the Local Markov Property (each variable is conditionally independent of its non-descendants given its parents):
  $$P(X_1, X_2, \dots, X_n) = \prod_{i=1}^n P(X_i \mid \text{Pa}(X_i))$$
* **Tree-Augmented Naive Bayes (TAN):Relax feature asumption $X_j$ by get feautre depend on class $Y$  and maxximun one other $\Pi_j$  be parent:
  $$P(\mathbf{x} \mid Y) = \prod_{j=1}^D P(X_j \mid Y, \Pi_j)$$
  $$P(\mathbf{x}, y) = P(y) \prod_{j=1}^D P(X_j \mid y, \Pi_j)$$
* **Failure Modes:** Inability to capture higher-order feature interactions ($>2$ parents) without expanding tree-width, leading to sample sparsity and exponential parameter explosion.

---

## B. Worked Example: d-separation on a Sensor Subgraph
Consider a four-variable kinematic sub-network representing inertial human dynamics: Body Acceleration ($A$), Total Jerk ($J$), Tilt Angle ($T$), and Motion Class ($Y$):
* **Graph Topology:** Directed edges $A \to J$, $A \to Y$, and $T \to Y$ (creating a collider at $Y$: $A \to Y \leftarrow T$).
* **Query 1: Is $A \perp T$ given $\emptyset$?**
  * The only undirected trail is $A \to Y \leftarrow T$. Because node $Y$ is a collider and neither $Y$ nor its descendants belong to evidence set $\emptyset$, the path is blocked by default. Hence, $A \perp T$ holds unconditionally.
* **Query 2: Is $A \perp T$ given $Y$?**
  * Conditioned on collider $Y \in E$, the convergent trail is activated due to Berkson's paradox ("explaining away"). Therefore, $A \not\perp T \mid Y$.
* **Query 3: Is $J \perp Y$ given $A$?**
  * The trail $J \leftarrow A \to Y$ forms a fork (common cause). Conditioned on parent $A \in E$, the path is blocked. Hence, $J \perp Y \mid A$.

---

## C. Code-to-Theory Trace
In our TAN experimental framework:
1. `compute_conditional_mutual_info(X, y)` evaluates class-conditional mutual information:
   $$I(X_i; X_j \mid Y) = \sum_{y, x_i, x_j} P(x_i, x_j, y) \log \frac{P(x_i, x_j \mid y)}{P(x_i \mid y) P(x_j \mid y)}$$
   defining the complete pairwise dependency weight matrix.
2. Kruskal's maximum spanning tree algorithm selects $D - 1$ edges with maximal mutual information, preventing cyclic dependencies and bounding the graph to tree-width 1.
3. Class-conditional inference traverses the topological tree order, multiplying localized distributions $P(y) \prod_j P(x_j \mid y, \Pi_j)$ in log-space.

---

## D. Controlled Experiment: Naive Bayes vs. TAN
Evaluated on our frozen UCI HAR subject-independent split across continuous inertial features:
* **Gaussian Naive Bayes (W06 Baseline):** Macro-F1 = 0.771. Posterior log-probabilities show severe overconfidence variance due to unmodeled cross-axial sensor correlations ($r > 0.80$).
* **TAN (1D Tree Feature Augmented):** Macro-F1 = 0.814 (+0.043 gain).
* **Observation:** Modeling pairwise tree dependencies across tri-axial accelerometer channels eliminates duplicate predictive evidence, significantly improving posterior calibration and decision boundaries.

---

## E. Failure Analysis & Structural Limitations
While TAN effectively captures first-order pairwise feature dependencies, it remains restricted to a tree-width of 1 ($\le 1$ feature parent). Tri-axial inertial systems frequently exhibit complex three-way interactions ($X, Y, Z$ simultaneous rotational dynamics). TAN cannot capture these higher-order joint constraints without expanding into full Bayesian networks, which risk sample sparsity and exponential parameter growth.

---

## F. Written-Exam Capsule
Bayesian Networks represent joint probability distributions via directed acyclic graphs using Local Markov factorization $P(X) = \prod P(X_i \mid \text{Pa}(X_i))$, avoiding exponential parameter explosion. Paths are blocked by observed non-colliders (chains, forks) and unobserved colliders. Tree-Augmented Naive Bayes resolves standard Naive Bayes overconfidence by superimposing a Chow-Liu maximum spanning tree based on $I(X_i; X_j \mid Y)$, retaining linear $O(D)$ inference tractability.

---

## G. Reflection
* **Gained understanding:** Understood the dual nature of colliders—unconditioned colliders protect marginal independence, whereas conditioning induces spurious correlation.
* **Next step:** Conclude Part I preparation by assembling the 2-page A4 exam sheet and Part I summary report.

---

## H. Inquiry Trail
* **Question Asked:** Why does observing a collider activate dependence between previously independent parent nodes?
* **Verification:** By Bayes' rule, observing evidence on a common effect restricts the sample space, making the realization of one cause informative regarding the conditional probability of the alternative cause.