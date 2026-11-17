# W12 — Principal Component Analysis

**Question I am trying to answer:** How can PCA reduce three features to two while preserving variation, and why are the resulting components uncorrelated?

**Starting intuition (retrospective):** Correlated features may describe the same variation, so fewer coordinates might represent the data. This intuition was developed during AI-assisted discussion; no pre-AI hypothesis or attempt commit was verified.

## A. Concept capsule

The curse of dimensionality describes difficulties caused by increasing feature count: sparse coverage, less informative distances in many settings, greater computational cost, and increased overfitting risk with limited samples.

PCA reduces dimensionality while retaining as much variance as possible. For a fixed number of components, this also minimizes squared reconstruction error. Variance measures spread around the mean; it does not guarantee predictive usefulness. PCA uses no class labels.

Principal components are uncorrelated, meaning their pairwise covariance is zero. They are not necessarily independent. Feature scaling matters because features with larger numerical variance can dominate PCA.

## B. One derivation or worked example

Consider four observations:

```text
X = [[12, 21, 32],
     [12, 19, 32],
     [ 8, 21, 28],
     [ 8, 19, 28]]
```

The column mean is $\mu=(10,20,30)$. Subtracting it gives rows $(2,1,2)$, $(2,-1,2)$, $(-2,1,-2)$, and $(-2,-1,-2)$.

The centered first and third features are identical. One valid choice of principal directions is

$$w_1=(1,0,1)/\sqrt{2},\qquad w_2=(0,1,0).$$

The divisor normalizes the first direction to unit length. The original point $(12,21,32)$ therefore becomes $(2\sqrt{2},1)$. Its reconstruction is

$$2\sqrt{2}w_1+w_2+\mu=(12,21,32).$$

The omitted direction $(1,0,-1)/\sqrt{2}$ has zero variance, so two dimensions suffice for exact reconstruction.

## C. Code-to-theory trace

In `src/from_scratch/pca.py`, `fit_pca` lines 15–16 implement centering $X_c=X-\mu$. For UCI HAR training, `Xc` has shape `(7352, 561)` and `mean` has shape `(561,)`.

SVD factors centered data as $X_c=USV^T$ in line 18. Each row of `Vt` is a principal direction, ordered by decreasing singular value. Lines 20–21 select `k` directions and calculate sample variances $s_i^2/(n-1)$, not percentages.

`transform` line 27 implements $Z=(X-\mu)W^T$, producing `(n, k)`. `inverse_transform` line 32 implements $\hat X=ZW+\mu$, producing `(n, d)`. New observations must use the training mean. Contract tests provide the local comparison with NumPy SVD; an external reference-code trace remains pending.

## D. One controlled experiment

`experiments/part2_post_midterm/w12_pca.py` evaluates the original UCI HAR training partition: 7,352 observations, 561 features, 21 subjects. Only retained dimension changes. Features are centered without additional variance scaling. One full PCA fit supplies nested subsets of directions; test data and activity labels are not loaded.

- **k = 10:** 80.50% variance retained; reconstruction MSE = 0.019344.
- **k = 30:** 89.06% retained; MSE = 0.010852.
- **k = 50:** 93.09% retained; MSE = 0.006860.
- **k = 100:** 97.30% retained; MSE = 0.002678.
- **k = 561:** 100% retained; MSE approximately zero.

MSE averages squared error over all matrix entries. Results in `results/w12_pca.json` show that 100 components preserve most training variance, but do not establish classification performance or generalization. The script checks orthonormality, decorrelation, and agreement between reconstruction SSE and discarded variance.

Both PCA contract tests also passed. Reproduce the experiment with `python experiments/part2_post_midterm/w12_pca.py`.

## E. Failure / misconception

An initial `transform` used lowercase `x` instead of parameter `X`, causing a `NameError`. Correcting the variable name resolved it. Another confusion was treating `Vt` as transformed observations: it contains directions; `Z` contains coordinates on those directions.

## F. Written-exam capsule

For covariance $\Sigma$, PCA chooses orthonormal eigenvectors so that $W\Sigma W^T$ is diagonal. Diagonal entries are component variances; off-diagonal zeros express decorrelation. Orthogonal axes alone do not guarantee decorrelation: the eigenvector choice matters.

## G. Reflection

The worked example explains projection; UCI HAR demonstrates the compression–reconstruction trade-off. Next: compare PCA and LDA on subject-disjoint validation data, without choosing dimensions from test results.

## H. Inquiry trail

AI explained PCA, supplied implementation and experiment code, and drafted this post. No pre-AI attempt commit was verified. Checks were the contract tests and recorded UCI HAR experiment. Independent textbook verification and closed-book reproduction remain pending; these checks do not establish independent authorship.
