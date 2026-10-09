# Homework 4 Corrections & Self-Review

**Course:** CO3117 Machine Learning — HK261  
**Scope:** Activity 1 — Likelihood as Evidence & Parameter Plausibility  
**Reference:** Tom Mitchell (1997), *Machine Learning*, Chapter 6.

---

## 1. Omission in First Attempt
In the original handwritten submission (`homework/hw4-submission.pdf`), the likelihood formula was stated ($L(\theta) \propto \theta^9 (1-\theta)^3$), but the qualitative interpretation of how the count of 9 heads in 12 tosses shapes parameter plausibility was not thoroughly elaborated.

---

## 2. Plausibility Interpretation (Without Deriving an Estimator)

### A. Likelihood Function
Given 9 heads and 3 tails in 12 independent tosses, the likelihood function up to proportionality is:
$$L(\theta) \propto \theta^9 (1 - \theta)^3, \quad \theta \in [0, 1]$$

### B. How the Observed Count Shapes Plausible Values of $\theta$
Without formally taking derivatives to derive an estimator, the empirical count $(9, 3)$ directly governs the plausibility curve of $\theta$:

1. **Peak of Plausibility (The Mode):**
   * Intuition directly connects the peak of the curve to the sample ratio: $\frac{9}{12} = 0.75$.
   * The value $\theta = 0.75$ represents the highest plausibility point because it perfectly matches the observed proportion of heads.

2. **Strict Falsification of Boundary Values:**
   * At $\theta = 0$ and $\theta = 1$, $L(\theta) = 0$.
   * Observing both heads and tails definitive rules out deterministic extremes (a coin with only heads or only tails is impossible).

3. **Asymmetry and Severe Penalty on Small Values:**
   * Because $9 > 3$, the exponent for heads dominates that of tails, pulling the entire likelihood curve to the right.
   * Parameter values indicating a fair or tail-biased coin ($\theta \le 0.5$) are assigned negligible likelihood ($L(\theta) \approx 0$), making them practically implausible.
   * The data concentrates the high-plausibility interval in the region around $[0.60, 0.85]$.

4. **Likelihood as Relative Evidence:**
   * The likelihood function is not a probability distribution over $\theta$ (it does not integrate to 1).
   * It serves strictly as relative evidence, comparing how compatible each candidate $\theta$ is with the actual 12 tosses.