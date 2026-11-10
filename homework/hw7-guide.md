# Homework 7: Support Vector Machines and Kernel Methods

**Course:** CO3117 Machine Learning — HK261  
**Due date:** 23:59 PM Wednesday 11/11/2026 (UTC+7)  
**Tag name:** `hw7`  
**Points:** 10 points (five activities; the points of each activity are printed on the problem sheet)  
**Scope:** Chapter 7 (Support Vector Machines), Weeks W10–W11  

---

## 🎯 Pedagogical Objectives
- Geometric margin optimization: Derivation of point-to-plane distance, functional vs geometric margins.
- Convex quadratic programming: Hard-margin primal formulation, canonical functional margin, margin width 2/||w||.
- Soft-margin & Hinge loss: Slack variables, parameter C, equivalence to empirical risk minimization.
- Duality & KKT conditions: Lagrangian derivation, Wolfe dual representation, support vector sparsity, intercept calculation.
- Non-linear kernels: Mercer's theorem, quadratic polynomial expansion, RBF Gaussian kernel, parameter gamma.
- Direct alignment with Final Exam Question 5 (SVM objective vs Logistic Regression, maximum margin, Kernel vs Neural Networks).

---

## 📋 Problem Outline
1. Activity 1: Maximum margin geometry, algebraic distance, scale invariance, hard-margin primal problem.
2. Activity 2: Soft-margin SVM, slack variables, Hinge loss equivalence, parameter C bias-variance, SVM vs LogReg sparsity.
3. Activity 3: Dual representation, Lagrangian derivation, stationarity conditions, KKT complementary slackness, support vectors.
4. Activity 4: Kernel trick, Mercer's condition, quadratic polynomial mapping phi(x), RBF kernel geometry, SVM vs Neural Networks.
5. Activity 5 (Assignment Bridge): Support vector fraction diagnostic and C/gamma grid sensitivity on project dataset.

*The complete official problem sheet is provided in this folder: [`homework/hw7-problems.pdf`](hw7-problems.pdf).*

---

## ✍️ Submission Instructions
1. **Handwritten First Attempt:** Solve all problems by hand on paper or with a digital stylus. Show full derivations; a bare final number earns 0 credit.
2. **Identification:** Put your **Full Name**, **Student ID**, and **HW7** at the top of page 1.
3. **Assignment Bridge:** Complete Activity 5 using your own longitudinal-assignment dataset and use case.
4. **Scan:** Scan all pages in order into **one single PDF file of at most 5 MB**.
5. **Placement:** Name your scan exactly `homework/hw7-submission.pdf`.
6. **Validation & Tagging:**
   ```bash
   git add homework/hw7-submission.pdf
   git commit -m "[homework] HW7 submission"
   python tools/check.py --checkpoint hw7
   git tag hw7
   git push origin main hw7
   ```
   *(Always push tags **one at a time**; never use `git push --tags`).*

---

## 📚 Recommended Literature & References
- Tom Mitchell (1997), *Machine Learning*, Chapter 4 & supplementary SVM notes.
- Christopher Bishop (2006), *Pattern Recognition and Machine Learning*, Chapter 7 (Sparse Kernel Machines).
- Corinna Cortes and Vladimir Vapnik (1995), *Support-Vector Networks*, Machine Learning 20:273-297.
- Course Lecture B08 / Deck 08 slides.

---

## 🔍 Self-Correction & Verification Protocol
No official worked solutions will be released prior to submission deadlines. After completing your handwritten submission, you are strongly encouraged to verify your calculations using course slides, study discussions with peers, and AI assistants (log your prompt strategies in `AI_USE.md`).

If you identify misconceptions or calculation errors, commit `homework/hw7-corrections.md` detailing the mistake, why it occurred, and the correct reasoning with citations. The corrections file must be committed after your original submission. Never replace, move, or delete your original submission scan or tag.
