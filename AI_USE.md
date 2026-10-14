# Inquiry-Based AI Assistance Log (`AI_USE.md`)

* **Student Name:** Bùi Đức Nguyên
* **Student ID:** 2452842
* **Course:** CO3117 - Machine Learning (Semester 261)
* **Repository:** `https://github.com/HCMUT-CO3117-261/ml-2452842`
* **Frozen Invariants:** UCI HAR Dataset (v1.0), Subject-Independent Split (21 Train / 9 Test), Metric: Macro-F1

---

## 1. Academic Integrity & Inquiry-Based Learning (IBL) Policy Statement

In strict compliance with the CO3117 Academic Integrity guidelines and the mandatory Inquiry-Based Learning (IBL) protocol:
1. AI assistants were utilized strictly as Socratic tutors, adversarial sanity checkers, and conceptual diagnostic aids. No generative AI was used to author first-attempt written drills, fabricate experimental data, or produce Depth-A implementations.
2. Every AI-assisted diagnostic session was preceded by an unassisted, prospective first-attempt commit (written drill scan or NumPy implementation).
3. All conceptual hints, mathematical derivations, and code diagnoses received from AI were verified independently against authoritative course texts, video lectures, and official documentation before committing changes.
4. All conceptual takeaways were subsequently reconstructed independently.

---

## 2. Master AI Interaction Summary Table

| Date | Week | Conceptual Problem / Learning Question | Pre-AI Artifact / Commit | AI Tool | Socratic Purpose / Interaction Mode | Primary Authoritative Source Used for Verification | Closed-Book Reproduction |
| :---: | :---: | :--- | :--- | :---: | :--- | :--- | :---: |
| 2026-09-23 | W01–W04 | Vanishing cross-term in Bias-Variance derivation & candidate thresholds in continuous Decision Tree splits | `exercises/release-baseline-w01-w04.pdf` | Gemini | Socratic sanity check on mathematical steps | Tom Mitchell (1997) *Machine Learning*, Ch. 3; Kevin Murphy (2022), Ch. 4 | Yes |
| 2026-10-02 | W05 | Geometric orientation of Perceptron weight vector & relative error in numerical gradient check for MLP bias vector $b_2$ | Commit `3d01eea` / `exercises/w05-first-attempt.pdf` | Gemini | Debugging gradient dimension mismatch & geometric intuition | François Chollet (2021) *Deep Learning with Python*; NPTEL Weeks 4–5 | Yes |
| 2026-10-06 | W06 | Extreme posterior polarization (>0.999 probability) and Brier score calibration degradation in Gaussian Naive Bayes | Commit `e9ea7dd` / `exercises/w06-first-attempt.pdf` | Gemini | Conceptual root-cause inquiry on spatial covariance violations | Kevin Murphy (2022) *Probabilistic Machine Learning*, Ch. 9; NPTEL Week 8 | Yes |
| 2026-10-10 | W07 | Induced dependence under V-structure colliders (explaining away) & bit-flip mutation bounds in GA feature selection | `exercises/w07-first-attempt.pdf` / `src/from_scratch/ga.py` | Gemini | Adversarial verification of d-separation path-blocking rules | Koller & Friedman (2009) *PGM*; Stephen Marsland (2009) *Machine Learning*, Ch. 10 | Yes |

---

## 3. Detailed Inquiry-Based Learning (IBL) Trails

### Episode 1: Course Weeks W01–W04 (Pre-release Catch-up & Baseline Foundations)
* **Date:** 2026-09-23
* **Learning Question:** In the Bias-Variance error decomposition for $y = f(x) + \epsilon$, why does the cross-term $\mathbb{E}[(f(x) - \hat{f}(x))\cdot\epsilon]$ vanish, and how are candidate split thresholds identified for continuous features without evaluating all distinct values?
* **Pre-AI Attempt State:** Completed unassisted handwritten diagnostic covering underfitting, overfitting, and entropy definitions (`exercises/release-baseline-w01-w04.pdf`).
* **Socratic Prompt & AI Guidance:** Prompted the assistant to challenge the conditional expectation step: *"Do not derive the full equation. Highlight the foundational independence assumption required for the cross-term to become zero."* The AI pointed out that zero-mean noise ($\mathbb{E}[\epsilon]=0$) and strict statistical independence between observation noise $\epsilon$ and the training sample set $\mathcal{D}$ (and thus $\hat{f}(x)$) cause the expected product to factor into $\mathbb{E}[f(x) - \hat{f}(x)] \cdot \mathbb{E}[\epsilon] = 0$. For continuous attributes, the AI prompted considering boundary transitions where class labels change.
* **Independent Verification:** Cross-referenced with Tom Mitchell (1997), Chapter 3 (Decision Tree Learning) and Kevin Murphy (2022), Section 4.5. Confirmed that sorting feature values and evaluating midpoints between adjacent samples with differing target labels yields identical splits to exhaustive search while reducing complexity from $\mathcal{O}(N)$ to adjacent boundary candidate evaluation.
* **Reconstruction & Takeaway:** Implemented custom `entropy` and `information_gain` routines in NumPy without library estimators. Able to derive the Bias-Variance decomposition on paper under closed-book conditions.

---

### Episode 2: Course Week W05 (Perceptron Geometry & Multilayer Perceptron Backpropagation)
* **Date:** 2026-10-02
* **Learning Question:** Why does adding $\eta y_i \mathbf{x}_i$ physically rotate the separating hyperplane past a misclassified positive instance, and why did a numerical gradient check report a relative error of $1.88 \times 10^{-1}$ on the second hidden layer bias vector $b_2$?
* **Pre-AI Attempt State:** First-attempt commit of `src/from_scratch/perceptron.py` and initial handwritten draft of backpropagation error signals (`exercises/w05-first-attempt.pdf`).
* **Socratic Prompt & AI Guidance:** Asked: *"Give me the vector geometric interpretation of adding $\mathbf{x}_i$ to the normal vector $\mathbf{w}$ without code, then diagnose where numerical gradient checks commonly deviate on bias terms."* The AI illustrated that the weight vector $\mathbf{w}$ acts as a normal pointing toward the positive half-space. If a positive instance $y_i = +1$ has $\mathbf{w}^T \mathbf{x}_i < 0$, it lies behind the hyperplane. Adding $\eta \mathbf{x}_i$ rotates $\mathbf{w}$ toward $\mathbf{x}_i$, shifting the orthogonal decision boundary past $\mathbf{x}_i$. For the gradient check issue, the AI suggested verifying whether the finite-difference perturbation was applied using matching 64-bit precision and whether the bias gradient was correctly summed across the minibatch axis rather than broadcasting a single element.
* **Independent Verification:** Reviewed François Chollet (2021), Chapter 2; and NPTEL IIT Madras Lecture 4 on Neural Networks. Verified gradient accumulation across samples: $\frac{\partial \mathcal{L}}{\partial \mathbf{b}^{(l)}} = \sum_{i=1}^N \boldsymbol{\delta}_i^{(l)}$.
* **Reconstruction & Takeaway:** Corrected `src/from_scratch/mlp.py` to ensure explicit `np.sum(delta, axis=0, keepdims=True)` along the batch dimension and standardized all parameters to `np.float64`. Re-ran `tests/contract/test_mlp.py`, passing with relative error $< 10^{-7}$.

---

### Episode 3: Course Week W06 (Gaussian Naive Bayes & Probability Miscalibration)
* **Date:** 2026-10-06
* **Learning Question:** Why does Gaussian Naive Bayes achieve 77.03% test accuracy on the UCI HAR dataset but exhibit extreme predicted posterior confidences (>0.999 in 92.74% of samples) and a high Brier score (0.4504)?
* **Pre-AI Attempt State:** Executed `metric.ipynb` yielding empirical confusion matrix and classification reports (`exercises/w06-first-attempt.pdf`).
* **Socratic Prompt & AI Guidance:** Asked: *"Explain from first principles the mathematical mechanism driving extreme posterior polarization in Naive Bayes on dense sensor data, without suggesting scikit-learn functions."* The AI explained that the conditional independence assumption treats all 561 features as orthogonal evidence channels:
  $$P(Y = c \mid \mathbf{x}) \propto P(Y = c) \prod_{j=1}^{561} P(x_j \mid Y = c)$$
  Because accelerometer and gyroscope signals exhibit spatial and temporal covariance, multiplying hundreds of correlated probability densities repeatedly compounds the same underlying physical signal, inflating log-likelihoods and pushing the softmax/normalized posterior to extreme binary limits (0 or 1).
* **Independent Verification:** Checked Kevin Murphy (2022), Section 9.3; and Bishop (2006) *Pattern Recognition and Machine Learning*, Chapter 4. Confirmed that while class-conditional independence often preserves the correct argmax classification ranking (yielding acceptable accuracy), it degrades calibration, leading to severe probability overconfidence.
* **Reconstruction & Takeaway:** Added variance floor smoothing $\epsilon = 10^{-9}$ in `src/from_scratch/naive_bayes.py` and documented the calibration paradox in `docs/weekly/w06-naive-bayes.md` and `report/part1_summary.pdf`.

---

### Episode 4: Course Week W07 (Bayesian Networks d-Separation & Genetic Algorithms)
* **Date:** 2026-10-10
* **Learning Question:** Why does conditioning on an intermediate variable in a chain ($A \to B \to C$) block dependence, whereas conditioning on a collider ($A \to B \leftarrow C$) induces dependence between otherwise independent causes?
* **Pre-AI Attempt State:** Completed unassisted handwritten diagrams for canonical three-node motifs in `exercises/w07-first-attempt.pdf`.
* **Socratic Prompt & AI Guidance:** Asked: *"Provide an intuitive real-world counterexample of the Explaining Away phenomenon for a collider, and state the exact algebraic condition under which d-separation is established."* The AI provided the classic wet grass scenario: Rain ($A$) and Sprinkler ($C$) are independent causes of Wet Lawn ($B$). If we observe the lawn is wet ($B=1$), learning that it rained ($A=1$) decreases the probability that the sprinkler was active, thereby coupling two independent variables through their observed common effect ($P(A \mid C, B) \neq P(A \mid B)$).
* **Independent Verification:** Cross-referenced Koller & Friedman (2009), Chapter 3; and the CO3117 course notes on Bayesian Networks and TAN. Confirmed that an undirected path between $X$ and $Y$ is blocked by evidence set $E$ if and only if every non-collider is in $E$ and every collider (and its descendants) is outside $E$.
* **Reconstruction & Takeaway:** Authored `exercises/w07-corrections.md` detailing d-separation rules and successfully implemented the multi-seed Genetic Algorithm feature selection experiment in `experiments/ga_selection.py`, confirming Hamming distance convergence across seeds 42, 1337, and 2026.

---

## 4. Attestation of Authorship

I hereby certify that all AI interactions summarized above complied with the course inquiry-based learning protocols. No AI-generated code or text was directly copied without independent understanding, mathematical verification, and closed-book reproduction.

* **Student Signature:** Bùi Đức Nguyên  
* **Date of Attestation:** 2026-10-13  
* **Part I Freeze Commit Target:** `part1-final`