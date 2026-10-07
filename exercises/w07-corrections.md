# W07 Written Drill Corrections & Self-Review

## (A) Bayesian Network Factorization
* **Chain Rule vs. BN Factorization:** By the general chain rule of probability, any joint distribution over $n$ variables factorizes as:
  $$P(X_1, X_2, \dots, X_n) = \prod_{i=1}^n P(X_i \mid X_1, \dots, X_{i-1})$$
  which scales exponentially in parameter complexity ($O(2^n)$ for binary variables) without structural constraints.
* **Local Markov Property:** In a Directed Acyclic Graph (DAG) $\mathcal{G}$, each node $X_i$ is conditionally independent of its non-descendants given its direct parents $\text{Pa}(X_i)$. The joint factorization collapses to:
  $$P(X_1, X_2, \dots, X_n) = \prod_{i=1}^n P(X_i \mid \text{Pa}(X_i))$$
* **Complexity Verification:** Verified that if the maximum in-degree is bounded by $k$, the total number of required CPT parameters is bounded by $O(n \cdot 2^k)$, avoiding exponential explosion.
* **Correction/Refinement:** Ensure topological ordering is verified prior to factorization so that no node conditions on its own descendants.

---

## (B) Three-Node Motifs & Active/Blocked Paths
* **1. Chain ($A \to B \to C$):**
  * *Unconditioned ($B \notin E$):* The path is active; evidence flows transitively ($A \not\perp C$).
  * *Conditioned on intermediate state ($B \in E$):* The path is blocked ($A \perp C \mid B$).
* **2. Fork / Common Cause ($A \leftarrow B \to C$):**
  * *Unconditioned ($B \notin E$):* The path is active due to spurious correlation induced by common parent $B$ ($A \not\perp C$).
  * *Conditioned on common cause ($B \in E$):* The path is blocked; observing $B$ decouples the joint confounding ($A \perp C \mid B$).
* **3. Collider / V-structure ($A \to B \leftarrow C$):**
  * *Unconditioned ($B \notin E$ and $\text{Descendants}(B) \cap E = \emptyset$):* The path is **blocked by default**; competing alternative causes are marginally independent ($A \perp C$).
  * *Conditioned on common effect ($B \in E$ or $\text{Descendants}(B) \cap E \neq \emptyset$):* The path becomes **active** ($A \not\perp C \mid E$) due to Berkson's paradox / the "explaining away" phenomenon.

---

## (C) Conditional Independence under Evidence (d-separation)
* **Formal Definition:** A trail between variables $X$ and $Y$ is blocked relative to evidence set $E$ if and only if there exists at least one node $V$ on the trail such that either:
  1. $V$ has convergent arrows ($A \to V \leftarrow C$, collider) and neither $V$ nor any of its descendants belongs to $E$.
  2. $V$ does not have convergent arrows (chain $A \to V \to C$ or fork $A \leftarrow V \to C$) and $V \in E$.
* **Global Independence Guarantee:** Nodes $X$ and $Y$ are d-separated by $E$ ($\text{d-sep}(X, Y \mid E)$) if and only if **all** paths between $X$ and $Y$ are blocked by $E$. This guarantees that $P \models (X \perp Y \mid E)$ for every probability distribution $P$ factorizable over DAG $\mathcal{G}$.
* **Self-Correction Check:** Confirmed that conditioning on a *descendant* of a collider activates the collider just as observing the collider itself would.

---

## (D) Naive Bayes (NB) vs. Tree-Augmented Naive Bayes (TAN)
* **Naive Bayes Inadequacy:** Assumes complete class-conditional independence between features:
  $$P(\mathbf{x} \mid Y) = \prod_{j=1}^D P(X_j \mid Y)$$
  On sensor modalities (such as UCI HAR tri-axial accelerometer channels), correlated dimensions cause massive double-counting of predictive evidence, producing extreme posterior probabilities ($> 0.9999$).
* **TAN Structure & Formulation:** Relax feature asumption $X_j$ by get feautre depend on class $Y$ và maxximun one other $\Pi_j$  be parent:
  $$P(\mathbf{x} \mid Y) = \prod_{j=1}^D P(X_j \mid Y, \Pi_j)$$
* **Chow-Liu Optimization:** The feature dependency backbone is constructed as a Maximum Weight Spanning Tree using class-conditional mutual information weights:
  $$I(X_i; X_j \mid Y) = \sum_{y} \sum_{x_i, x_j} P(x_i, x_j, y) \log \frac{P(x_i, x_j \mid y)}{P(x_i \mid y) P(x_j \mid y)}$$
* **Trade-off Verification:** TAN captures first-order pairwise dependencies while preserving linear $O(D)$ exact inference complexity via topological traversal.

---

## Sources Cited
* Kevin P. Murphy, *Probabilistic Machine Learning: An Introduction*, MIT Press, 2022 (Chapter 3 & Chapter 4).
* Daphne Koller and Nir Friedman, *Probabilistic Graphical Models: Principles and Techniques*, MIT Press, 2009.
* Course Lecture Notes CO3117 (Week 7: Bayesian Networks, Graphical Models, and Structure Learning).