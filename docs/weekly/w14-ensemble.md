# W14 — Bagging, Boosting, and AdaBoost

**Question I am trying to answer.** How does sequential reweighting affect activity recognition when bagging and AdaBoost both use decision stumps?

**Working hypothesis.** AdaBoost may do better because each successive stump can focus on mistakes from the preceding round. Reweighting could also amplify noisy labels or ambiguous windows. This hypothesis was formulated for this draft after the AI discussion.

## A. Concept capsule

Bagging trains learners independently on bootstrap samples drawn with replacement and aggregates their predictions to reduce variance. Boosting builds an ensemble sequentially. AdaBoost stands for Adaptive Boosting. It updates training-sample weights after each round so the next learner pays more attention to current mistakes. Each fitted learner receives a vote weight based on its weighted training error.

## B. One derivation or worked example

Consider four samples A through D with initial weights of 0.25. The first stump misclassifies only C, so its weighted error is 0.25 and its binary vote weight is $\alpha_1=\tfrac12\ln(3)\approx0.549$. The update multiplies C's weight by $e^{\alpha_1}$ and the other weights by $e^{-\alpha_1}$. Normalization gives C weight 0.5 and each other sample weight $1/6$.

If stump 2 correctly classifies C and misses only D, its weighted error is $1/6$ and $\alpha_2=\tfrac12\ln(5)\approx0.805$. After normalization, D has weight 0.5, C has weight 0.3, and A and B have weight 0.1 each. If C's class is +1, the two stump votes on C sum to $-0.549+0.805=0.256$, so the ensemble predicts +1.

## C. Code-to-theory trace

In [the benchmark](../../experiments/part2_post_midterm/w14_ensemble.py), `BaggingClassifier` fits each stump on a bootstrap sample and averages class probabilities. `AdaBoostClassifier` fits stumps using updated sample weights and combines their weighted class votes. The six-class benchmark uses scikit-learn's multiclass SAMME. Section B traces the binary formulation.

## D. One controlled experiment

Both ensembles use 50 depth-one trees, the same subject-disjoint validation fold from the UCI HAR training partition, and seeds 42, 1337, and 2026. The majority classifier and unrestricted decision tree provide the frozen protocol baselines. The official test partition stays sealed. The script records macro-F1, accuracy, and confusion matrices for each run.

Across all three seeds, bagging scored 0.2248 macro-F1 and 37.96% accuracy, and AdaBoost scored 0.1715 macro-F1 and 34.23% accuracy. The majority baseline scored 0.0547 macro-F1, and the unrestricted tree ranged from 0.7833 to 0.8245. The [saved confusion matrices](../../results/w14_ensemble.json) show that at seed 42, bagging labeled all 184 downstairs windows as STANDING, while AdaBoost labeled all 184 as WALKING. The results run against the working hypothesis for this fold and this stump budget.

```powershell
python experiments/part2_post_midterm/w14_ensemble.py
```

## E. Failure / misconception

A stump can predict C correctly and still cast a weak vote if it misses other samples with substantial total weight. Sample weights change between training rounds. Each stump's vote weight stays fixed across inputs, while its predicted class can vary.

## F. Written-exam capsule

AdaBoost means Adaptive Boosting. Bagging trains learners independently on bootstrap samples, while boosting trains them sequentially. AdaBoost increases the weights of misclassified samples, decreases the weights of correctly classified samples, and normalizes them. In binary classification, it predicts the sign of the sum of the weighted learner predictions.

## G. Reflection

The four-sample example makes it possible to track the two kinds of weight separately. Repeating the benchmark across more held-out subject groups would test whether the observed confusion patterns persist.

## H. Inquiry trail

See the [written drill](../../exercises/w14-first-attempt.pdf) in commit `758fe0a`. I asked how a stump could classify sample C correctly and still have a weak vote. The discussion clarified that a stump's vote weight depends on its weighted error across the training set. AI also helped draft the post and benchmark. Course-note verification and closed-book practice are pending.
