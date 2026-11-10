# Homework 9: Ensemble Learning: Bagging, Boosting and AdaBoost

**Course:** CO3117 Machine Learning — HK261  
**Due date:** 23:59 PM Wednesday 02/12/2026 (UTC+7)  
**Tag name:** `hw9`  
**Points:** 10 points (five activities; the points of each activity are printed on the problem sheet)  
**Scope:** Chapter 9 (Ensemble Methods), Week W14  

---

## 🎯 Pedagogical Objectives
- Bagging principles: Bootstrap sampling with replacement, aggregation for regression vs classification, out-of-bag validation.
- Ensemble variance reduction: Mathematical proof of Var(mean) = rho*sigma^2 + (1-rho)*sigma^2/M and role of feature bagging in Random Forest.
- Boosting principles: Sequential learning of weak learners, error-focused adaptive training, bias reduction vs variance reduction.
- AdaBoost mathematical derivation: Exponential loss stage-wise optimization, exact derivation of classifier weight alpha_t.
- Instance weight dynamics: Explicit weight update formula, numerical simulation, and weighted vote combination H(x).
- Direct alignment with Final Exam Question 2 (AdaBoost definition, sequential vs bagging, weight update, final combination).

---

## 📋 Problem Outline
1. Activity 1: Bootstrap Aggregating, ensemble variance formula derivation, Random Forest feature subsampling, OOB estimation.
2. Activity 2: AdaBoost historical origin & weak learnability, sequential vs parallel training, deep trees vs decision stumps, noise sensitivity.
3. Activity 3: Exponential loss stage-wise derivation, decomposition into correct/incorrect sums, exact derivation of alpha_t.
4. Activity 4: Weight update equation w_{t+1}(i), numerical trace on 4-sample toy dataset, normalization Z_t, final decision rule H(x).
5. Activity 5 (Assignment Bridge): Random Forest vs Boosting estimator scaling benchmark and feature importance on project dataset.

*The complete official problem sheet is provided in this folder: [`homework/hw9-problems.pdf`](hw9-problems.pdf).*

---

## ✍️ Submission Instructions
1. **Handwritten First Attempt:** Solve all problems by hand on paper or with a digital stylus. Show full derivations; a bare final number earns 0 credit.
2. **Identification:** Put your **Full Name**, **Student ID**, and **HW9** at the top of page 1.
3. **Assignment Bridge:** Complete Activity 5 using your own longitudinal-assignment dataset and use case.
4. **Scan:** Scan all pages in order into **one single PDF file of at most 5 MB**.
5. **Placement:** Name your scan exactly `homework/hw9-submission.pdf`.
6. **Validation & Tagging:**
   ```bash
   git add homework/hw9-submission.pdf
   git commit -m "[homework] HW9 submission"
   python tools/check.py --checkpoint hw9
   git tag hw9
   git push origin main hw9
   ```
   *(Always push tags **one at a time**; never use `git push --tags`).*

---

## 📚 Recommended Literature & References
- Tom Mitchell (1997), *Machine Learning*, Chapter 8 notes.
- Robert Schapire and Yoav Freund (2012), *Boosting: Foundations and Algorithms*, MIT Press.
- Leo Breiman (2001), *Random Forests*, Machine Learning 45:5-32.
- Course Lecture B07 / Deck 07 slides.

---

## 🔍 Self-Correction & Verification Protocol
No official worked solutions will be released prior to submission deadlines. After completing your handwritten submission, you are strongly encouraged to verify your calculations using course slides, study discussions with peers, and AI assistants (log your prompt strategies in `AI_USE.md`).

If you identify misconceptions or calculation errors, commit `homework/hw9-corrections.md` detailing the mistake, why it occurred, and the correct reasoning with citations. The corrections file must be committed after your original submission. Never replace, move, or delete your original submission scan or tag.
