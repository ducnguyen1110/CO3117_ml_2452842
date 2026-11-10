# Handwritten Homework Sets (HW1 to HW10)

Ten formative handwritten homework sets spanning Part I (Pre-Midterm) and Part II (Post-Midterm).
Each set has five activities (Activities 1–4 theoretical derivations & numerical traces, Activity 5 Assignment Bridge) and is worth 10.0 points in total.

### Part I: Pre-Midterm Sets (HW1 to HW5)

| Set | Topic | Tag | Deadline (GitHub receives tag) | Assessment Format | Problem Sheet | Guide |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| **HW1** | Foundations: workflow, evaluation, generalisation | `hw1` | 2026-10-07 07:00 | Formative handwritten + self-check | [`hw1-problems.pdf`](hw1-problems.pdf) | [`hw1-guide.md`](hw1-guide.md) |
| **HW2** | Decision trees: impurity, splits, pruning | `hw2` | 2026-10-07 07:00 | Formative handwritten + self-check | [`hw2-problems.pdf`](hw2-problems.pdf) | [`hw2-guide.md`](hw2-guide.md) |
| **HW3** | Artificial neural networks: Perceptron, dynamics | `hw3` | 2026-10-07 07:00 | Formative handwritten + self-check | [`hw3-problems.pdf`](hw3-problems.pdf) | [`hw3-guide.md`](hw3-guide.md) |
| **HW4** | Bayesian learning and Bayesian networks | `hw4` | 2026-10-14 23:59 | Formative handwritten + self-check | [`hw4-problems.pdf`](hw4-problems.pdf) | [`hw4-guide.md`](hw4-guide.md) |
| **HW5** | Genetic algorithms: representation & search | `hw5` | 2026-10-14 23:59 | Formative handwritten + self-check | [`hw5-problems.pdf`](hw5-problems.pdf) | [`hw5-guide.md`](hw5-guide.md) |

### Part II: Post-Midterm Sets (HW6 to HW10 — Final Exam Preparation)

| Set | Topic | Tag | Deadline (GitHub receives tag) | Assessment Format | Problem Sheet | Guide |
|:---:|---|:---:|:---:|:---:|:---:|:---:|
| **HW6** | Hidden Markov Models and Sequence Modeling | `hw6` | 2026-11-11 23:59 | Formative handwritten + self-check | [`hw6-problems.pdf`](hw6-problems.pdf) | [`hw6-guide.md`](hw6-guide.md) |
| **HW7** | Support Vector Machines and Kernel Methods | `hw7` | 2026-11-11 23:59 | Formative handwritten + self-check | [`hw7-problems.pdf`](hw7-problems.pdf) | [`hw7-guide.md`](hw7-guide.md) |
| **HW8** | Dimensionality Reduction: PCA and LDA | `hw8` | 2026-12-02 23:59 | Formative handwritten + self-check | [`hw8-problems.pdf`](hw8-problems.pdf) | [`hw8-guide.md`](hw8-guide.md) |
| **HW9** | Ensemble Learning: Bagging, Boosting and AdaBoost | `hw9` | 2026-12-02 23:59 | Formative handwritten + self-check | [`hw9-problems.pdf`](hw9-problems.pdf) | [`hw9-guide.md`](hw9-guide.md) |
| **HW10** | Generative vs Discriminative, CRF and Review | `hw10` | 2026-12-09 23:59 | Formative handwritten + self-check | [`hw10-problems.pdf`](hw10-problems.pdf) | [`hw10-guide.md`](hw10-guide.md) |

---

## How to Submit

1. **Write by hand**, on paper or with a stylus. Show complete derivations and reasoning; unsupported final answers receive 0 credit.
2. Put your **Full Name**, **Student ID**, and the **Set Number** (e.g. `HW6`) legibly at the top of Page 1.
3. Work independently. Open-notes: lecture notes and textbooks are allowed; AI tools, solution manuals, and peer copying are forbidden until your submission is tagged. Record any later AI use under `AI_USE.md`.
4. Scan all pages in order into **ONE single PDF file of at most 5 MB**. Name it `homework/hwN-submission.pdf` (where `N` = 1 to 10).
5. Commit, check, tag, and push:
   ```bash
   git add homework/hwN-submission.pdf
   git commit -m "[homework] HWN submission"
   python tools/check.py --checkpoint hwN
   git tag hwN
   git push origin main hwN
   ```
   *(Always push tags **one at a time**; never use `git push --tags`).*

---

## Self-Checking and Corrections

No official worked solutions are published prior to submission deadlines. After completing your handwritten submission, you are encouraged to verify your calculations using course slides, discussion with peers, and AI assistants (logging prompt strategies under `AI_USE.md`).

If you discover misconceptions or calculation errors, write `homework/hwN-corrections.md`: detail what was wrong, why, and the corrected reasoning with citations. The corrections file must be committed after the submission. Never replace, delete, or move the original submission or its tag.

---

## Alignment with Written Final Exam & Longitudinal Assignment

The Part II homework sets directly mirror the theoretical and computational problems on the 90-minute Written Final Examination (Code 504):
- **HW7:** Aligns with Final Exam Question 5 (SVM objective vs Logistic Regression, Maximum Margin, Kernel Trick vs Deep Networks).
- **HW8:** Aligns with Final Exam Question 1 (Curse of Dimensionality, PCA Goals, Variance Maximization, Decorrelation).
- **HW9:** Aligns with Final Exam Question 2 (AdaBoost definition, Sequential vs Bagging, Weight updates, Weighted combination).
- **HW10:** Aligns with Final Exam Question 3 (Diamond Bayesian Network d-separation) and Question 4 (Generative vs Discriminative).

The last activity of every set (**Activity 5: Assignment Bridge**) connects theoretical derivations directly to your individual course project dataset.
