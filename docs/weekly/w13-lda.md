# W13 — LDA, Feature Engineering, and Dimensionality Reduction

**Question I am trying to answer:** Does preserving variance or using class labels produce better activity classification with fewer features?

**Status:** AI-assisted study draft; personal reconstruction and independent source verification remain pending.

## A. Concept capsule

PCA is unsupervised: it finds orthogonal directions that maximize retained variance without using labels. LDA is supervised: it seeks directions with high between-class scatter relative to within-class scatter. Both create new features through linear projection rather than selecting original columns.

For a direction $w$, Fisher's criterion is

$$J(w)=\frac{w^T S_B w}{w^T S_W w}.$$

Here, $S_B$ measures differences between class means, while $S_W$ measures variation within classes. Linear separation may be insufficient for nonlinear class structure. LDA directions can also become unreliable with limited or noisy training data.

## B. One derivation or worked example

For $C$ classes, the weighted deviations of class means from the overall mean sum to zero. Therefore, their span has at most $C-1$ independent directions, giving

$$d_{LDA}\leq\min(p,C-1).$$

UCI HAR has 561 features and six activity classes, so LDA provides at most five useful dimensions. PCA has no class-count restriction. In the recorded standardized training split, 62 components retain 90.08% of variance; 101 retain 95.07%. These thresholds describe compression, not guaranteed predictive quality.

## C. Code-to-theory trace

In [the comparison script](../../experiments/part2_post_midterm/hw8_5b_lda.py), `main` connects three steps to theory:

- `StandardScaler().fit(X[train])` estimates scaling from training subjects only.
- `PCA(...).fit(X_train)` and `np.searchsorted(...)` select the smallest dimension reaching 90% cumulative training variance.
- `lda.fit(X_train, y[train])` learns supervised directions; `lda.transform(...)` maps both partitions into five coordinates.

The local PCA implementation's `fit_pca` performs centering and SVD; `transform` computes $(X-\mu)W^T$. External implementation dissection remains pending.

## D. One controlled experiment

The recorded experiment changes representation while keeping the first subject-disjoint GroupKFold split and logistic classifier fixed: 5,932 training windows and 1,420 validation windows. Scaling and reduction use training data only; the official test partition is not loaded. Logistic regression uses $C=1$, with no tuning.

Recorded [results](../../results/hw8_5b_lda.json):

- Original standardized features: 561 dimensions; Macro-F1 0.8691; accuracy 88.03%.
- PCA: 62 dimensions; Macro-F1 0.8135; accuracy 82.54%.
- LDA: five dimensions; Macro-F1 0.9057; accuracy 91.13%.

LDA performs best on this fold while reducing dimension by 99.11%. This does not establish general superiority: only one fold was evaluated, and fixed regularization affects representations differently.

Class-separation analysis uses confusion matrices: PCA confuses SITTING with STANDING in 32 windows, versus five for LDA. The existing PCA scatter shows only two components, retaining 57.76% of training variance; it cannot establish separation in the full representation. An LDA scatter comparison remains pending.

## E. Failure / misconception

Preserving 90% of variance does not preserve 90% of classification information. PCA's lower score is consistent with losing useful directions, but does not prove that mechanism. Projection and regularization also change classifier behavior.

## F. Written-exam capsule

PCA preserves overall variance without labels. LDA uses labels to emphasize class separation. With six classes, LDA has at most five useful dimensions. Reduction can hurt when discarded directions carry predictive information. Choose dimensions using training and validation evidence while keeping the test set sealed.

## G. Reflection

The comparison separates compression quality from classification quality. Next steps are additional subject-disjoint folds, comparable classifier tuning, and an LDA visualization.

## H. Inquiry trail

First-attempt evidence: [drill](../../exercises/w13-first-attempt.pdf), commit `7cc8995`; its unassisted status was not independently verified. AI supplied explanations and drafted this post from local scripts and saved results. Experiments were not rerun for this draft. Course-note/textbook verification and closed-book reconstruction remain pending.
