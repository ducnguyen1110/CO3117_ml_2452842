# W12 Written Drill Corrections — Principal Component Analysis

These expanded answers address the four questions discussed in this session. They are AI-assisted study notes, not a verified account of an independent first attempt. Independent source review and closed-book reproduction remain pending.

## (A) Curse of dimensionality and consequences

### Exam answer

The curse of dimensionality refers to difficulties that arise as the number of features increases. The feature space grows rapidly, so a fixed number of observations provides increasingly sparse coverage. Models may require much more data, distances can become less informative, computation becomes more expensive, and overfitting becomes more likely when irrelevant or noisy features are included.

### Explanation and example

Suppose each feature is divided into ten intervals. One feature gives ten cells, two give one hundred, and three give one thousand. With $d$ features, the grid contains $10^d$ cells. Maintaining comparable coverage therefore requires rapidly increasing numbers of observations. This illustrates space growth; it is not a universal sample-complexity formula for every dataset.

In many high-dimensional distributions, nearest and farthest distances become relatively similar. This can weaken distance-based methods such as KNN and clustering. Extra features also increase storage and computational costs and may introduce accidental patterns that fail on new data.

Dimensionality reduction can help when the observations lie near a lower-dimensional structure. However, high dimensionality does not automatically make every model fail: the data structure, sample size, regularization, and relevance of features matter.

## (B) Two goals of PCA

### Exam answer

PCA seeks a lower-dimensional representation that preserves as much variance as possible. It constructs orthogonal principal directions and retains the directions with the largest projected variances. For a fixed retained dimension, maximizing retained variance is equivalent to minimizing squared reconstruction error. The resulting principal components are also uncorrelated.

### Mathematical explanation

Let $X_c=X-\mu$ be centered data and let the rows of $W\in\mathbb{R}^{k\times d}$ be orthonormal. Projection and reconstruction are

$$Z=X_cW^T,\qquad \hat X=ZW+\mu.$$

For sample covariance $\Sigma=X_c^TX_c/(n-1)$, PCA solves

$$\max_{WW^T=I_k}\operatorname{tr}(W\Sigma W^T).$$

The solution consists of eigenvectors associated with the largest eigenvalues. PC1 captures the greatest variance; PC2 captures the greatest variance subject to being orthogonal to PC1, and subsequent directions follow the same rule.

This explains two common ways of describing PCA's goals: reducing dimensions while preserving variance, and maximizing projected variance while obtaining decorrelated coordinates. Decorrelation alone does not select the best reduced representation: the largest-variance directions must be retained.

In the recorded UCI HAR training experiment, 100 of 561 components retain approximately 97.30% of total variance. This does not mean 97.30% classification accuracy: PCA does not use activity labels, and high variance need not imply high predictive value.

## (C) Meaning of variance

### Exam answer

Variance measures how widely values are distributed around their mean. It is based on squared deviations from that mean. A small variance indicates tightly grouped values, while a large variance indicates greater spread. In PCA, projected variance measures how widely observations spread along a candidate direction.

### Calculation and interpretation

For observations $x_1,\ldots,x_n$, the sample variance is

$$s^2=\frac{1}{n-1}\sum_{i=1}^{n}(x_i-\bar x)^2.$$

For the complete finite population, its variance instead uses denominator $n$. The implementation and contract tests require sample variance, so they use $n-1$.

For example, both $(4,5,6)$ and $(0,5,10)$ have mean 5. Their sample variances are respectively

$$\frac{1+0+1}{2}=1,\qquad \frac{25+0+25}{2}=25.$$

The second group has greater spread despite having the same mean. Squaring prevents positive and negative deviations from cancelling. Variance has squared units; its square root, standard deviation, has the original units.

For a unit direction $w$, projected values are $z=X_cw$, and their sample variance is $w^T\Sigma w$. Requiring unit length prevents artificial variance inflation by multiplying the direction by a large number. If $X_c=USV^T$, variance along the $i$th principal direction is $s_i^2/(n-1)$.

## (D) Decorrelation of principal components

### Exam answer

Principal components are mutually uncorrelated: the covariance between any two different components is zero. PCA achieves this by choosing orthonormal eigenvectors of the covariance matrix as its new directions. The covariance matrix of projected data is therefore diagonal. Uncorrelated components are not necessarily statistically independent.

### Meaning of the covariance matrix

Covariance measures whether two variables tend to deviate from their respective means together. Positive covariance indicates a shared direction of change; negative covariance indicates opposite directions. Zero covariance means no linear correlation when both variances are nonzero.

In a covariance matrix, diagonal entries are individual variances and off-diagonal entries are pairwise covariances. If $w_i,w_j$ are orthonormal eigenvectors and $\Sigma w_j=\lambda_jw_j$, then

$$\operatorname{Cov}(PC_i,PC_j)=w_i^T\Sigma w_j
=\lambda_jw_i^Tw_j=0\quad(i\ne j).$$

Thus

$$\operatorname{Cov}(Z)=W\Sigma W^T
=\operatorname{diag}(\lambda_1,\ldots,\lambda_k).$$

Selecting arbitrary perpendicular axes is insufficient; the eigenvector choice is what diagonalizes covariance.

### Small example

Take centered observations $(2,1,2)$, $(2,-1,2)$, $(-2,1,-2)$, and $(-2,-1,-2)$. Valid PCA coordinates are

$$PC_1=(x+z)/\sqrt2,\qquad PC_2=y.$$

Their paired values are $(2\sqrt2,1)$, $(2\sqrt2,-1)$, $(-2\sqrt2,1)$, and $(-2\sqrt2,-1)$. Both means are zero, so their sample covariance is

$$\frac{2\sqrt2-2\sqrt2-2\sqrt2+2\sqrt2}{3}=0.$$

For each value of PC1, PC2 takes both signs: there is no linear trend between them.

Finally, zero covariance does not rule out nonlinear dependence. If $U$ takes $-1,0,1$ with equal probabilities and $V=U^2$, their covariance is zero, yet knowing $U$ determines $V$. PCA guarantees decorrelation, not general independence.

## Local evidence and remaining verification

- Implementation: `src/from_scratch/pca.py`.
- Contract checks: `tests/contract/test_pca.py`; both tests passed during this session.
- UCI HAR experiment: `experiments/part2_post_midterm/w12_pca.py` and `results/w12_pca.json`.
- Independent textbook review and closed-book reconstruction are still to be completed; numerical tests do not replace those steps.
