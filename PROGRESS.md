# PROGRESS

One row per Course Week. Post and Drill are relative links; First evidence and Revision commit are
commit hashes (at least 7 characters). `python tools/check.py` verifies every row up to the current week.

| Period | Topic | Post | Drill | First evidence | Revision commit | Tag | Status |
|---|---|---|---|---|---|---|---|
| W01-W04 | PRE-RELEASE catch-up (Foundations, Decision Tree) | [catch-up](docs/pre-release/PRE_RELEASE_CATCHUP.md) | [release baseline](exercises/release-baseline-w01-w04.pdf) | 6f3ebce | e3d6bd4| release-baseline | PRE-RELEASE |
| W05 | Perceptron, Delta Rule & Neural Networks (ANN) + onboarding | [docs/weekly/w05-perceptron.md](docs/weekly/w05-perceptron.md) |[exercises/w05-first-attempt.pdf](exercises/w05-first-attempt.pdf)  |8342d14  |24ae552  | w05 | COMPLETED |
| W06 | Bayesian learning / Naive Bayes | [docs/weekly/w06-naive-bayes.md](docs/weekly/w06-naive-bayes.md)| [exercises/w06-first-attempt.pdf](exercises/w06-first-attempt.pdf) | b6ef34a | 66baf5d | w06 | COMPLETED |
| W07 | Genetic Algorithms & Bayesian Networks (TAN), Part I closeout | [docs/weekly/w07-bayesian-networks.md](docs/weekly/w07-bayesian-networks.md) | [exercises/w07-first-attempt.pdf](exercises/w07-first-attempt.pdf) | 11a1ca1 | 88c973a | w07, part1-final | ACTIVE |
| W08 | MIDTERM (16 Oct) | [docs/weekly/w08-midterm.md](docs/weekly/w08-midterm.md) | [exercises/w08-rehearsal.pdf](exercises/w08-rehearsal.pdf) | n/a | n/a | w08-midterm | MIDTERM |
| W09 | HMM / sequence modelling | [docs/weekly/w09-hmm.md](docs/weekly/w09-hmm.md) | [exercises/w09-first-attempt.pdf](exercises/w09-first-attempt.pdf)   |  170a707| 8eb97b9 | w09 | COMPLETED |
| W10 | SVM: maximum and soft margin | [docs/weekly/w10-svm.md](docs/weekly/w10-svm.md) | [exercises/w10-first-attempt.pdf](exercises/w10-first-attempt.pdf)  | 4a49d64 | ba08d0d | w10 |  COMPLETED |
| W11 | Kernel SVM, cross-model comparison |   [docs/weekly/w11-kernel-svm.md](docs/weekly/w11-kernel-svm.md) | [exercises/w11-first-attempt.pdf](exercises/w11-first-attempt.pdf)  | 44a3891 | c687257 | w11 | COMPLETED |
| W12 | PCA, curse of dimensionality |  [docs/weekly/w12-pca.md](docs/weekly/w12-pca.md) | [exercises/w12-first-attempt.pdf](exercises/w12-first-attempt.pdf)  | 76e1e48 | 32738f9 | w12 | COMPLETED |
| W13 | LDA, feature engineering |  [docs/weekly/w13-lda.md](docs/weekly/w13-lda.md) | [exercises/w13-first-attempt.pdf](exercises/w13-first-attempt.pdf)   | 7cc8995 | f369611 | w13 | COMPLETED |
| W14 | Bagging, boosting, AdaBoost |   [docs/weekly/w14-ensemble.md](docs/weekly/w14-ensemble.md) | [exercises/w14-first-attempt.pdf](exercises/w14-first-attempt.pdf)   | 758fe0a | ce3320d | w14 | COMPLETED |
| W15 | Generative vs discriminative, Logistic/MaxEnt, CRF, synthesis |  |  |  |  | w15, part2-final |  |

Status values: PRE-RELEASE (W01-W04), ACTIVE (current week), DONE (tag pushed), MIDTERM (W08).
W08: link the compact entry and the timed rehearsal if you have them (for example `docs/weekly/w08-midterm.md`,
`exercises/w08-rehearsal.pdf`); the two-state commit rule does not apply.

Example of a completed row:

`| W05 | Perceptron, Delta Rule & ANN | [post](docs/weekly/w05-perceptron-ann.md) | [drill](exercises/w05-first-attempt.pdf) | 3f9c2ab | 8d41e07 | w05 | DONE |`
