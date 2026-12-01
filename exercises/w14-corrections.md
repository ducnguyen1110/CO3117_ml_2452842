# W14 Written Drill Corrections — Bagging, Boosting, and AdaBoost

Expanded answers to the four questions in the [handwritten first attempt](w14-first-attempt.pdf), committed as `758fe0a`. The original answers capture the main ideas. The additions below spell out the weight update and show how the final vote is calculated.

## A. What does AdaBoost mean?

AdaBoost stands for **Adaptive Boosting**. It combines a sequence of weak learners, often decision stumps, into an ensemble classifier. A decision stump is a tree with a single split. AdaBoost is adaptive because it changes the training weight of each sample after each round based on whether that round's learner classified it correctly. The next learner therefore gives more attention to mistakes made in the current round.

## B. How do bagging and boosting differ during training?

Bagging trains each learner independently on a bootstrap sample drawn from the training set with replacement. A training example can appear several times in one bootstrap sample and be absent from another. The learners can train in parallel. For classification, their outputs can be combined by majority vote or by averaging their class probabilities. Aggregating diverse learners helps reduce prediction variance.

Boosting trains learners sequentially. In AdaBoost, each learner uses the sample weights updated by the previous round. For example, when the first stump misclassifies sample C, the second stump gives C greater weight during training. It may still misclassify C if the best available split makes that mistake.

## C. How does AdaBoost update the sample weights?

In binary AdaBoost, labels $y_i$ and predictions $h_t(x_i)$ take values in $\{-1,+1\}$. Initially, each of the $N$ training samples has weight $w_1(i)=1/N$. In round $t$, the weighted error $\epsilon_t$ is the sum of the current weights of samples misclassified by learner $h_t$. For $0<\epsilon_t<0.5$, its vote weight and the next sample weights are

$$
\alpha_t=\frac12\ln\frac{1-\epsilon_t}{\epsilon_t},
\qquad
w_{t+1}(i)=\frac{w_t(i)e^{-\alpha_t y_i h_t(x_i)}}{Z_t}.
$$

The normalization factor $Z_t$ is the sum of all updated weights before division. A misclassified sample is multiplied by $e^{\alpha_t}$, and a correctly classified sample is multiplied by $e^{-\alpha_t}$. After division by $Z_t$, the weights sum to one.

For example, start with four samples A, B, C, and D, each weighted $1/4$. If stump 1 misses only C, then $\epsilon_1=1/4$ and $\alpha_1=\tfrac12\ln 3\approx0.549$. The normalized weights of A, B, C, and D become $(1/6,1/6,1/2,1/6)$. If stump 2 gets C right and misses only D, its weighted error is $1/6$ and its vote weight is $\tfrac12\ln 5\approx0.805$. The next sample weights become $(0.1,0.1,0.3,0.5)$. C's weight falls from $0.5$ to $0.3$, while D's rises from $1/6$ to $0.5$.

## D. How are the final predictions combined?

Each fitted learner has a fixed vote weight $\alpha_t$. Its predicted class $h_t(x)$ may change with the input $x$. In binary classification, AdaBoost adds the signed votes and takes the sign of the result.

$$
H(x)=\operatorname{sign}\!\left(\sum_{t=1}^T\alpha_t h_t(x)\right).
$$

Suppose C belongs to class $+1$ in the example above. Stump 1 votes $-0.549$ and stump 2 votes $+0.805$. Their total is about $+0.256$, so the ensemble predicts $+1$. If stump 2 had a weighted error of $0.45$ across training, its vote weight would be only $0.100$ even if it classified C correctly. In that case the two votes would sum to about $-0.449$, and the ensemble would predict $-1$.
