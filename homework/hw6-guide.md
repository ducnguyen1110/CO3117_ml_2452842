# Homework 6: Hidden Markov Models and Sequence Modeling

**Course:** CO3117 Machine Learning — HK261  
**Due date:** 23:59 PM Wednesday 11/11/2026 (UTC+7)  
**Tag name:** `hw6`  
**Points:** 10 points (five activities; the points of each activity are printed on the problem sheet)  
**Scope:** Chapter 6 (Part II - Sequence Modeling), Week W09  

---

## 🎯 Pedagogical Objectives
- Sequence modeling foundations: hidden state transitions, emission probabilities, and initial distribution.
- Fundamental conditional independence properties: first-order Markov and output independence assumptions.
- Efficient observation evaluation: step-by-step hand execution of the Forward algorithm recursion.
- Backward recursion & posterior decoding: state occupancy probability and perils of local state choices.
- Dynamic programming: Trellis induction and backtracking via the Viterbi algorithm for optimal state paths.
- Assignment Bridge: Formulating sequence-aware versus cross-sectional i.i.d. framing on project dataset.

---

## 📋 Problem Outline
1. Activity 1: HMM formalization, Markov/output independence assumptions, joint distribution factorization.
2. Activity 2: Forward algorithm execution on a 2-state HMM with observation O=(v1, v2), alpha recursion, total likelihood.
3. Activity 3: Backward algorithm execution, initialization beta_T=1, posterior state occupancy gamma_t(i).
4. Activity 4: Viterbi trellis dynamic programming decoding, forward recursion, backpointers, optimal path Q*.
5. Activity 5 (Assignment Bridge): Sequence-aware vs i.i.d. analytical study on course project dataset in MODEL_LOG.md.

*The complete official problem sheet is provided in this folder: [`homework/hw6-problems.pdf`](hw6-problems.pdf).*

---

## ✍️ Submission Instructions
1. **Handwritten First Attempt:** Solve all problems by hand on paper or with a digital stylus. Show full derivations; a bare final number earns 0 credit.
2. **Identification:** Put your **Full Name**, **Student ID**, and **HW6** at the top of page 1.
3. **Assignment Bridge:** Complete Activity 5 using your own longitudinal-assignment dataset and use case.
4. **Scan:** Scan all pages in order into **one single PDF file of at most 5 MB**.
5. **Placement:** Name your scan exactly `homework/hw6-submission.pdf`.
6. **Validation & Tagging:**
   ```bash
   git add homework/hw6-submission.pdf
   git commit -m "[homework] HW6 submission"
   python tools/check.py --checkpoint hw6
   git tag hw6
   git push origin main hw6
   ```
   *(Always push tags **one at a time**; never use `git push --tags`).*

---

## 📚 Recommended Literature & References
- Tom Mitchell (1997), *Machine Learning*, Chapter 6.
- Kevin Murphy (2022), *Probabilistic Machine Learning: An Introduction*, Chapter 17 (Markov & Hidden Markov Models).
- Lawrence Rabiner (1989), *A Tutorial on Hidden Markov Models and Selected Applications in Speech Recognition*.
- Course Lecture B09 / Deck 09 slides.

---

## 🔍 Self-Correction & Verification Protocol
No official worked solutions will be released prior to submission deadlines. After completing your handwritten submission, you are strongly encouraged to verify your calculations using course slides, study discussions with peers, and AI assistants (log your prompt strategies in `AI_USE.md`).

If you identify misconceptions or calculation errors, commit `homework/hw6-corrections.md` detailing the mistake, why it occurred, and the correct reasoning with citations. The corrections file must be committed after your original submission. Never replace, move, or delete your original submission scan or tag.
