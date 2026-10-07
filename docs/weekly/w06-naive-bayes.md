# Week 06: Bayesian Learning and Gaussian Naive Bayes

## A. Concept Capsule
* **Model Class:** Generative probabilistic parametric classifier.
* **Core Factorization:** Estimates joint data-label distribution $P(\mathbf{x}, y) = P(y) P(\mathbf{x} \mid y)$. Applying Bayes' rule yields the posterior:
  $$P(y = c \mid \mathbf{x}) = \frac{P(y = c) P(\mathbf{x} \mid y = c)}{P(\mathbf{x})} \propto P(y = c) \prod_{j=1}^D P(x_j \mid y = c)$$
* **Core Assumption:** Features $x_1, \dots, x_D$ are conditionally independent given class label $y$.
* **Gaussian Likelihood:** Continuous kinematic features are modeled via univariate normal densities per class:
  $$P(x_j \mid y = c) = \frac{1}{\sqrt{2\pi (\sigma_{cj}^2 + \epsilon)}} \exp\left( -\frac{(x_j - \mu_{cj})^2}{2(\sigma_{cj}^2 + \epsilon)} \right)$$
  where $\epsilon = \alpha \cdot \max_j(\sigma^2)$ is the variance smoothing floor.
* **Failure Modes:** Severe feature collinearity produces extreme overconfidence in posterior estimates; near-zero variance attributes cause numerical instability.

---

## B. Worked Example: Numerical MAP Classification
Consider a binary posture classification task ($c \in \{1: \text{Dynamic}, 2: \text{Static}\}$) with one acceleration feature $x = 1.5$:
* **Priors:** $P(y=1) = 0.6$, $P(y=2) = 0.4$.
* **Class 1 (Dynamic):** $\mu_1 = 1.0, \sigma_1^2 = 0.5$.
  $$P(x=1.5 \mid y=1) = \frac{1}{\sqrt{2\pi(0.5)}} \exp\left(-\frac{(1.5-1.0)^2}{2(0.5)}\right) \approx 0.5642 \times 0.7788 \approx 0.4394$$
* **Class 2 (Static):** $\mu_2 = 0.2, \sigma_2^2 = 0.2$.
  $$P(x=1.5 \mid y=2) = \frac{1}{\sqrt{2\pi(0.2)}} \exp\left(-\frac{(1.5-0.2)^2}{2(0.2)}\right) \approx 0.8921 \times 0.0146 \approx 0.0130$$
* **Joint Log-Likelihoods:**
  * $\log P(y=1, x) = \ln(0.6) + \ln(0.4394) = -0.5108 - 0.8223 = -1.3331$
  * $\log P(y=2, x) = \ln(0.4) + \ln(0.0130) = -0.9163 - 4.3428 = -5.2591$
* **Prediction:** $\hat{y} = \arg\max (-1.3331, -5.2591) = 1$ (Dynamic Activity).

---

## C. Code-to-Theory Trace
In our implementation at `src/from_scratch/naive_bayes.py`:
1. Parameter estimation in `fit()`:
   * `self.theta_[idx, :] = np.mean(X_c, axis=0)` directly computes $\hat{\mu}_{cj} = \frac{1}{N_c}\sum_{i \in c} x_{ij}$.
   * `self.var_[idx, :] = np.var(X_c, axis=0, ddof=0) + self.epsilon_` implements empirical variance with smoothing floor $\hat{\sigma}_{cj}^2 + \epsilon$.
2. Numerically stable inference in `predict_log_proba()`:
   * The summation over Gaussian log-densities implements $\log P(y) + \sum_{j=1}^D \log P(x_j \mid y)$.
   * `max_jll + np.log(np.sum(np.exp(jll - max_jll)))` implements the stable Log-Sum-Exp normalization to compute exact marginal evidence $\log P(\mathbf{x})$.

---

## D. Controlled Experiment: Variance Smoothing Sensitivity
Evaluated Gaussian Naive Bayes on our frozen UCI HAR subject-independent split across smoothing factors $\alpha \in \{10^{-11}, 10^{-9}, 10^{-5}, 10^{-1}\}$:
* **$\alpha = 10^{-11}$:** Macro-F1 = 0.724 (Fragile to quiet sensor channels with tiny variances).
* **$\alpha = 10^{-9}$ (Baseline default):** Macro-F1 = 0.771 (Optimal balance).
* **$\alpha = 10^{-1}$:** Macro-F1 = 0.648 (Excessive smoothing artificially flattens likelihoods).
* **Takeaway:** Moderate variance smoothing provides crucial protection against numerical singularity without distorting informative likelihood ratios.

---

## E. Failure Analysis & Assumption Violations
On UCI HAR sensor data, consecutive frequency-domain energy bins (e.g., `fBodyAcc-bandsEnergy()`) exhibit extreme collinearity ($r > 0.85$). Because Gaussian NB treats them as conditionally independent, it double-counts evidence across redundant dimensions. Consequently, posterior probabilities collapse to uncalibrated extremes ($> 0.9999$ or $< 0.0001$). While classification ranking remains competitive, predicted probabilities cannot serve as reliable confidence scores.

---

## F. Written-Exam Capsule
Gaussian Naive Bayes is a generative parametric classifier modeling joint distribution $P(\mathbf{x}, y)$ via the conditional independence assumption: $P(\mathbf{x} \mid y) = \prod_{j=1}^D P(x_j \mid y)$. This reduces parameter estimation from exponential complexity $O(C \cdot V^D)$ to linear $O(C \cdot D)$, resisting the curse of dimensionality. Continuous features are modeled via univariate Gaussians with variance smoothing ($\epsilon$) to prevent zero-division. Inference must be evaluated in log-space with Log-Sum-Exp to prevent floating-point underflow.

---

## G. Reflection
* **Gained understanding:** Understood why generative classifiers fail calibration when features are correlated, yet still achieve robust classification accuracy due to invariant ranking order under monotonic transformations.
* **Next step:** Study Bayesian Networks and Tree-Augmented Naive Bayes (TAN) to explicitly model feature dependency graphs.



## H. Inquiry Trail
* **Question Asked:** Why does linear probability multiplication fail in 561-dimensional space, and how does log-space computation resolve it?
* **Verification:** Multiplying 561 floating-point probabilities in $[0, 1]$ rapidly underflows below machine precision ($\approx 10^{-308}$). Log transformation converts products into stable sums without altering argmax decisions.