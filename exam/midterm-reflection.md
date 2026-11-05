# Midterm Examination Diagnostic Reflection & Post-Mortem Analysis

* **Student Name:** Bùi Đức Nguyên
* **Student ID:** 2452842
* **Course:** CO3117 - Machine Learning (Semester 261)
* **Date:** 2026-10-19
* **Artifact Path:** `exam/midterm-reflection.md`
* **Status:** Part II Learning Evidence (Prospective Bridge)

---

## 1. Executive Summary & Diagnostic Outcome
Following the completion of the timed midterm rehearsal and the closed-book midterm examination covering Chapters 1 through 6, this reflection documents critical tactical errors, theoretical gaps, and systemic execution bottlenecks. 

In the timed diagnostic rehearsal, I achieved **5.75 / 10.0 points**:
* **Problem 1 (Evaluation Metrics & Data Leakage):** 1.75 / 2.50 pts
* **Problem 2 (Decision Trees & Information Gain):** 2.40 / 2.50 pts
* **Problem 3 (Logistic Regression & Gradient Optimization):** 1.60 / 2.50 pts
* **Problem 4 (Bayesian Networks & Probabilistic Reasoning):** **0.00 / 2.50 pts** (Unattempted due to time exhaustion)

---

## 2. Root-Cause Analysis of Errors & Misconceptions

### 2.1 Exam Pacing & Time Allocation Exhaustion
* **Failure Mode:** I spent excessive time manually verifying multi-digit floating-point calculations in Problems 1 and 2 (e.g., Gini impurity fractions and arithmetic weighted averages). Consequently, I ran out of time and completely unattempted Problem 4 (25% of the total exam weight).
* **Corrective Rule:** Enforce a strict **15-minute ceiling** per 2.5-point question block. In future exams, prioritize concise conceptual definitions, graphical reasoning, and qualitative model comparisons before committing to intensive manual arithmetic.

### 2.2 Algebraic Gaps in Gradient Derivations
* **Failure Mode:** In Problem 3, I stated the Binary Cross-Entropy loss derivative and Sigmoid activation derivative correctly in isolation, but failed to show the complete algebraic cancellation:
  $$\frac{\partial \mathcal{L}}{\partial z} = \frac{\hat{y} - y}{\hat{y}(1 - \hat{y})} \cdot \hat{y}(1 - \hat{y}) = \hat{y} - y$$
* **Corrective Understanding:** In written constructed-response questions, instructors grade intermediate deductive steps. Omitting the denominator cancellation forfeits intermediate derivation credit.

### 2.3 Graphical Models & d-Separation Fragility
* **Failure Mode:** Leaving Problem 4 unattempted revealed lingering hesitation around directed graphical model factorization and d-separation criteria under evidence.
* **Core Takeaways Formalized:**
  * **Chain ($A \to B \to C$) & Fork ($A \leftarrow B \to C$):** Conditioning on intermediate node $B$ blocks the active path ($A \perp C \mid B$).
  * **Collider / V-Structure ($A \to B \leftarrow C$):** Marginally independent ($A \perp C$). Conditioning on $B$ or its descendants *opens* the path, inducing conditional dependence ($A \not\perp C \mid B$) through the "explaining away" phenomenon.

---

## 3. Concrete Action Plan for Part II

1. **Foundational Bridge to HMM (Week 9):**
   * Before implementing the Forward and Viterbi algorithms for sequence modeling in W09, thoroughly review conditional probability factorization and state transition independence assumptions.
2. **Cheat Sheet Iteration:**
   * Condense redundant qualitative prose on the living two-page A4 cheat sheet (`exam/a4-notes-part2-final.pdf`) to prioritize essential matrix identities, dynamic programming recurrence relations, and kernel formulations.
3. **Written-Exam Practice Routine:**
   * During the Part II weekly drills (W09–W15) and the 90-minute Mock Final, practice under exam conditions (with a handheld scientific calculator and the permitted two-A4 sheet, but no notes or unauthorized materials)