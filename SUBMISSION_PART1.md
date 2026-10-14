# CO3117 Machine Learning — Part I Submission Dossier

* **Course:** CO3117 Machine Learning (Semester 261)
* **Student Name:** Bùi Đức Nguyên
* **Student ID:** 2452842
* **Repository:** `https://github.com/HCMUT-CO3117-261/ml-2452842`
* **Official Graded Checkpoint Tag:** `part1-final`
* **Deadline:** 14 October 2026, 23:59 (Two days prior to Midterm Examination)

---

## 1. Frozen Experimental Protocol
* **Dataset:** UCI Machine Learning Repository — Human Activity Recognition Using Smartphones (v1.0)
* **Task Formulation:** 6-class discrete categorical activity recognition (Walking, Walking Upstairs, Walking Downstairs, Sitting, Standing, Laying)
* **Feature Dimension:** 561-dimensional kinematic and spectral feature vectors (2.56s sliding window, 50 Hz sampling rate, 50% window overlap)
* **Split Policy:** Strict subject-independent group split across 30 participants (21 training subjects with 7,352 samples, 9 sealed test subjects with 2,947 samples)
* **Preprocessing Discipline:** StandardScaler fitted solely on the training partition $(\mu_{\text{train}}, \sigma_{\text{train}})$ and applied without re-estimation to validation/test sets
* **Primary Evaluation Metric:** Macro-averaged F1-Score (Macro-F1)
* **Secondary Metrics:** Overall Accuracy, $6 \times 6$ Confusion Matrix, Brier Score
* **Reproducible Protocol Seeds:** `[42, 1337, 2026]`

---

## 2. Part I Required Deliverables Checklist
- [x] `SUBMISSION_PART1.md` (This portfolio index and synthesis checklist)
- [x] `report/part1_summary.pdf` (Interim scientific summary report, 5 pages, typed)
- [x] `exam/a4-notes-part1-midterm.pdf` (Handwritten 2-page A4 midterm cheat sheet)
- [x] `protocol.yaml` (Frozen experimental invariants and seed configuration)
- [x] `PROGRESS.md` (Weekly progress dashboard tracking W01–W07 milestones)
- [x] `AI_USE.md` (Inquiry-based AI assistance disclosure log)
- [x] `MODEL_LOG.md` (Per-model experimental log and reference dissection notes)
- [x] `REFERENCES.md` (Academic textbooks, lectures, and reference repositories cited)

---

## 3. Master Comparison Benchmark Table (Part I Models)

All models evaluated strictly on the 2,947 sealed test instances under the frozen protocol:

| Model Family | Implementation Depth | Core Hyperparameters / Setup | Train Macro-F1 | Test Macro-F1 | Test Acc (%) | Runtime / Latency |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Dummy Baseline** | Reference (C) | Most frequent class heuristic (Laying) | 0.0512 | 0.0520 | 18.22% | < 0.01 s |
| **Decision Tree (Default)** | Depth-B (Catch-up) | Unconstrained tree (`max_depth=18`, 163 leaves) | 1.0000 | 0.8595 | 86.22% | 2.60 s |
| **Decision Tree (Pruned)** | Depth-B (Catch-up) | Complexity control (`max_depth=6`, 31 leaves) | 0.9412 | 0.8487 | 85.44% | 1.29 s |
| **Gaussian Naive Bayes** | Depth-A (NumPy) | Variance smoothing floor $\epsilon=10^{-9}$ | 0.7521 | 0.7672 | 77.03% | 0.0385 s |
| **MLP Model A (Small)** | Depth-A (NumPy) | 561-32-6, ReLU, Softmax, $L_2$ reg | 1.0000 | **0.9493** | **94.77%** | 6.06 s |
| **MLP Model B (Large)** | Depth-A (NumPy) | 561-128-6, ReLU, Softmax, $L_2$ reg | 1.0000 | 0.9480 | 94.94% | 5.03 s |
| **GA + Decision Tree** | Depth-B (GA Subset) | 7 Features selecte | 0.6480(best fitness) |  |   |11.15s

---

## 4. Evidence Trail (Weeks W01–W07 & Homework Artifacts)

### Weekly Theory Posts & Handwritten Drills:
* **W01–W04 (Pre-release Catch-up & Baseline Gate R0):**
  - Theory Post: [`docs/pre-release/PRE_RELEASE_CATCHUP.md`](docs/pre-release/PRE_RELEASE_CATCHUP.md)
  - Handwritten Drill: [`exercises/release-baseline-w01-w04.pdf`](exercises/release-baseline-w01-w04.pdf)
* **W05 (Perceptron / Delta Rule / Multilayer Perceptron):**
  - Theory Post: [`docs/weekly/w05-perceptron.md`](docs/weekly/w05-perceptron.md)
  - Handwritten Drill: [`exercises/w05-first-attempt.pdf`](exercises/w05-first-attempt.pdf)
  - Corrections: [`exercises/w05-corrections.md`](exercises/w05-corrections.md)
* **W06 (Bayesian Learning & Gaussian Naive Bayes):**
  - Theory Post: [`docs/weekly/w06-naive-bayes.md`](docs/weekly/w06-naive-bayes.md)
  - Handwritten Drill: [`exercises/w06-first-attempt.pdf`](exercises/w06-first-attempt.pdf)
  - Corrections: [`exercises/w06-corrections.md`](exercises/w06-corrections.md)
* **W07 (Genetic Algorithms & Bayesian Networks / TAN):**
  - Theory Post: [`docs/weekly/w07-bayesian-networks.md`](docs/weekly/w07-bayesian-networks.md)
  - Handwritten Drill: [`exercises/w07-first-attempt.pdf`](exercises/w07-first-attempt.pdf)
  - Corrections: [`exercises/w07-corrections.md`](exercises/w07-corrections.md)

### Handwritten Homework Portfolio (HW1–HW5):
* **HW1 (Foundations & Generalisation):** [`homework/hw1-submission.pdf`](homework/hw1-submission.pdf)
* **HW2 (Decision Trees):** [`homework/hw2-submission.pdf`](homework/hw2-submission.pdf)
* **HW3 (Artificial Neural Networks):** [`homework/hw3-submission.pdf`](homework/hw3-submission.pdf)
* **HW4 (Bayesian Learning & Likelihood):** [`homework/hw4-submission.pdf`](homework/hw4-submission.pdf)
* **HW5 (Genetic Algorithms):** [`homework/hw5-submission.pdf`](homework/hw5-submission.pdf)

---

## 5. Academic Integrity Statement & Verification Attestation
I hereby declare and attest that:
1. All Depth-A algorithms residing in `src/from_scratch/` were authored independently in pure NumPy without high-level estimator libraries (scikit-learn, PyTorch, TensorFlow).
2. The prospective two-state commit history (first attempt followed by revision) has been preserved without retrospective back-dating or history rewriting.
3. All AI-assisted interactions adhered to the Inquiry-Based Learning (IBL) protocol and are disclosed transparently in `AI_USE.md`.
4. I am prepared for a closed-book ownership check and oral verification on any derivation, code segment, or experimental conclusion contained in this portfolio.