# W13 Written Drill Corrections — PCA and LDA

Expanded answers after AI-assisted discussion. Original artifact: [w13-first-attempt.pdf](w13-first-attempt.pdf), commit `7cc8995`. These notes explain the four topics; they do not attribute specific mistakes to the original scan, which was not reviewed here. Independent course-source verification and closed-book reproduction remain pending.

## (A) PCA vs LDA objective

### Exam answer

PCA finds directions that maximize the variance retained in a lower-dimensional representation. LDA finds directions that emphasize separation between labeled classes by maximizing between-class scatter relative to within-class scatter. Therefore, PCA preserves overall variation, whereas LDA prioritizes information about class membership.

### Detailed explanation

For centered data with covariance $\Sigma$, the first PCA direction solves

$$\max_{\|w\|=1} w^T\Sigma w.$$

Subsequent directions maximize variance subject to orthogonality. For a fixed dimension, PCA also minimizes squared reconstruction error among orthogonal linear projections.

For one LDA direction, Fisher's criterion is

$$\max_w \frac{w^T S_B w}{w^T S_W w},$$

where $S_B$ describes differences between class means and $S_W$ describes spread within classes. A large ratio favors separated means and compact within-class projections. Neither method guarantees perfect separation, especially for overlapping or nonlinear class structure.

## (B) Supervised vs unsupervised reduction

### Exam answer

PCA is unsupervised because fitting it requires features but no labels. LDA is supervised because fitting it requires both features and class labels. Both transformations must be fitted using training data only and then applied to validation or test observations.

### Detailed explanation

PCA can identify large variations even when class membership is unknown. LDA needs labels to calculate each class mean and its within-class scatter. After fitting LDA, transforming a new observation requires its features, not its unknown label.

In cross-validation, scaling and reduction must be fitted separately within each training fold. Fitting PCA on all observations leaks information about the validation distribution despite its unsupervised objective. Validation labels may color a scatter plot or evaluate predictions, but must not determine the fitted projection.

## (C) Maximum useful LDA dimension

### Exam answer

With $p$ input features and $C$ classes, LDA has at most $\min(p,C-1)$ useful discriminant dimensions. UCI HAR has 561 features and six classes, so its maximum is five. Additional rank deficiencies may reduce this limit.

### Detailed explanation

Let $\mu_c$ denote a class mean, $n_c$ its sample count, and $\mu$ the overall mean. Then

$$\sum_{c=1}^{C} n_c(\mu_c-\mu)=0.$$

Thus, the class-mean deviation vectors are linearly dependent, and their span has dimension at most $C-1$. Between-class scatter cannot provide more independent separation directions.

For binary classification, LDA therefore supplies at most one useful direction. PCA has no class-count limit. Choose its retained dimension using training explained variance and validation performance; choose two dimensions for plotting only when that visualization serves the analysis.

## (D) When dimensionality reduction can hurt

### Exam answer

Reduction can hurt when discarded directions contain predictive information. PCA may remove a low-variance but class-relevant direction. LDA can also perform poorly when estimated class structure is unreliable or a linear projection loses information needed by the classifier.

### Detailed explanation and experiment

Imagine two independent features: one has large class-independent noise, while the other has small variance but separates class means. One-component PCA may retain the noisy direction and discard the useful one.

The saved UCI HAR comparison uses identical subject-disjoint partitions and logistic regression: original features achieve Macro-F1 0.8691; PCA with 62 dimensions achieves 0.8135; LDA with five achieves 0.9057. These results demonstrate that retaining 90% variance does not guarantee preserved classification performance.

Only one validation fold was evaluated, with fixed regularization. Repeat across subject-disjoint folds and tune classifiers comparably before drawing broader conclusions. A 2D plot alone cannot measure the predictive information retained in the complete representation.

Evidence: [comparison script](../experiments/part2_post_midterm/hw8_5b_lda.py) and [recorded results](../results/hw8_5b_lda.json). No experiment was rerun for these notes.
