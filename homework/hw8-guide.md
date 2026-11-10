# Homework 8: Dimensionality Reduction: PCA and LDA

**Course:** CO3117 Machine Learning — HK261  
**Due date:** 23:59 PM Wednesday 02/12/2026 (UTC+7)  
**Tag name:** `hw8`  
**Points:** 10 points (five activities; the points of each activity are printed on the problem sheet)  
**Scope:** Chapter 8 (Dimensionality Reduction), Weeks W12–W13  

---

## 🎯 Pedagogical Objectives
- The Curse of Dimensionality: Volume explosion, space sparsity, distance concentration, and sample size growth.
- Principal Component Analysis (PCA): Derivation of variance maximization and reconstruction error minimization via Lagrange multipliers.
- Spectral properties: Covariance matrix eigensystem, component orthogonality, and complete feature decorrelation.
- Spectrum analysis & Scree plot: Cumulative explained variance ratio, elbow rule, and necessity of standardization.
- Linear Discriminant Analysis (LDA): Fisher's criterion, within/between-class scatter matrices, generalized eigenvalues.
- Direct alignment with Final Exam Question 1 (Curse of dimensionality, PCA goals, variance maximization, decorrelation).

---

## 📋 Problem Outline
1. Activity 1: Curse of dimensionality, metric concentration, practical problems, two primary goals of PCA, unsupervised nature.
2. Activity 2: PCA mathematical derivation: quadratic form u^T Sigma u, Lagrangian optimization, largest eigenvalue, reconstruction error.
3. Activity 3: Eigenvector orthogonality, sample covariance of principal components, decorrelation proof, cumulative variance ratio.
4. Activity 4: LDA formulation, scatter matrices S_W and S_B, Fisher's criterion ratio, maximum C-1 dimensions, PCA vs LDA counterexample.
5. Activity 5 (Assignment Bridge): Eigenvalue spectrum, PCA 2D projection, and raw vs PCA vs LDA classifier benchmark on project dataset.

*The complete official problem sheet is provided in this folder: [`homework/hw8-problems.pdf`](hw8-problems.pdf).*

---

## ✍️ Submission Instructions
1. **Handwritten First Attempt:** Solve all problems by hand on paper or with a digital stylus. Show full derivations; a bare final number earns 0 credit.
2. **Identification:** Put your **Full Name**, **Student ID**, and **HW8** at the top of page 1.
3. **Assignment Bridge:** Complete Activity 5 using your own longitudinal-assignment dataset and use case.
4. **Scan:** Scan all pages in order into **one single PDF file of at most 5 MB**.
5. **Placement:** Name your scan exactly `homework/hw8-submission.pdf`.
6. **Validation & Tagging:**
   ```bash
   git add homework/hw8-submission.pdf
   git commit -m "[homework] HW8 submission"
   python tools/check.py --checkpoint hw8
   git tag hw8
   git push origin main hw8
   ```
   *(Always push tags **one at a time**; never use `git push --tags`).*

---

## 📚 Recommended Literature & References
- Tom Mitchell (1997), *Machine Learning*, Chapter 9 notes.
- Hastie, Tibshirani, Friedman (2009), *The Elements of Statistical Learning*, Chapter 14 (Unsupervised Learning).
- Ian Jolliffe (2002), *Principal Component Analysis*, Springer.
- Course Lecture B10 / Deck 10 slides.

---

## 🔍 Self-Correction & Verification Protocol
No official worked solutions will be released prior to submission deadlines. After completing your handwritten submission, you are strongly encouraged to verify your calculations using course slides, study discussions with peers, and AI assistants (log your prompt strategies in `AI_USE.md`).

If you identify misconceptions or calculation errors, commit `homework/hw8-corrections.md` detailing the mistake, why it occurred, and the correct reasoning with citations. The corrections file must be committed after your original submission. Never replace, move, or delete your original submission scan or tag.
