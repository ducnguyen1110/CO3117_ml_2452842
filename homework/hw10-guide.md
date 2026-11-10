# Homework 10: Generative vs Discriminative, CRF and Comprehensive Review

**Course:** CO3117 Machine Learning — HK261  
**Due date:** 23:59 PM Wednesday 09/12/2026 (UTC+7)  
**Tag name:** `hw10`  
**Points:** 10 points (five activities; the points of each activity are printed on the problem sheet)  
**Scope:** Chapters 10 & 11, Week W15  

---

## 🎯 Pedagogical Objectives
- Generative versus Discriminative modeling: P(X, Y) vs P(Y|X), Vapnik's principle, parameter allocation, missing data advantages.
- Diamond Bayesian Network d-separation: Formal proof of conditional independence on X->Y, X->Z, Y->W, Z->W.
- Multiclass Logistic Regression / Softmax: Constant invariance, cross-entropy loss, gradient derivation, residual update mechanics.
- Structured prediction & Linear-chain CRFs: Potential functions, partition function Z(x), overcoming label bias, overlapping features.
- Master course synthesis: Comparative evaluation across all 8 major model families studied throughout the semester.
- Direct alignment with Final Exam Question 3 (Diamond BN d-separation) and Question 4 (Generative vs Discriminative).

---

## 📋 Problem Outline
1. Activity 1: P(X, Y) vs P(Y|X), concrete examples, Vapnik's principle for classification, practical advantages of generative models.
2. Activity 2: Diamond Bayesian network d-separation analysis (Y and Z marginal, given X, given W, X and Z given Y).
3. Activity 3: Softmax probability distribution, parameter redundancy (w_K=0), cross-entropy loss, gradient derivation with residual vector.
4. Activity 4: Linear-chain CRF formulation, partition function Z(x), MEMM label bias problem, CRF vs HMM overlapping features, Viterbi decoding.
5. Activity 5 (Assignment Bridge): Master Model Comparison Matrix spanning all 8 model families and empirical ranking on project dataset.

*The complete official problem sheet is provided in this folder: [`homework/hw10-problems.pdf`](hw10-problems.pdf).*

---

## ✍️ Submission Instructions
1. **Handwritten First Attempt:** Solve all problems by hand on paper or with a digital stylus. Show full derivations; a bare final number earns 0 credit.
2. **Identification:** Put your **Full Name**, **Student ID**, and **HW10** at the top of page 1.
3. **Assignment Bridge:** Complete Activity 5 using your own longitudinal-assignment dataset and use case.
4. **Scan:** Scan all pages in order into **one single PDF file of at most 5 MB**.
5. **Placement:** Name your scan exactly `homework/hw10-submission.pdf`.
6. **Validation & Tagging:**
   ```bash
   git add homework/hw10-submission.pdf
   git commit -m "[homework] HW10 submission"
   python tools/check.py --checkpoint hw10
   git tag hw10
   git push origin main hw10
   ```
   *(Always push tags **one at a time**; never use `git push --tags`).*

---

## 📚 Recommended Literature & References
- Andrew Ng and Michael Jordan (2001), *On Discriminative vs. Generative Classifiers: A comparison of logistic regression and naive Bayes*.
- John Lafferty, Andrew McCallum, Fernando Pereira (2001), *Conditional Random Fields: Probabilistic Models for Segmenting and Labeling Sequence Data*.
- Judea Pearl (1988), *Probabilistic Reasoning in Intelligent Systems: Networks of Plausible Inference*.
- Course Lecture B11 / Deck 11 slides.

---

## 🔍 Self-Correction & Verification Protocol
No official worked solutions will be released prior to submission deadlines. After completing your handwritten submission, you are strongly encouraged to verify your calculations using course slides, study discussions with peers, and AI assistants (log your prompt strategies in `AI_USE.md`).

If you identify misconceptions or calculation errors, commit `homework/hw10-corrections.md` detailing the mistake, why it occurred, and the correct reasoning with citations. The corrections file must be committed after your original submission. Never replace, move, or delete your original submission scan or tag.
