# JobShield AI — Technical Project Report

**Project Title:** JobShield AI — An Explainable Machine Learning-Based Fake Job Posting Detection System  
**Date:** December 2026  

---

## 1. Project Objective
Online recruitment fraud exposes job seekers to advance-fee scams, counterfeit check schemes, and identity theft. **JobShield AI** is a full-stack Machine Learning and Natural Language Processing web application designed to screen both pasted job circulars (**Quick Scan**) and structured job listings (**Detailed Scan**) while providing transparent, mathematically grounded explanations and independent contextual safety checks.

---

## 2. Dataset & Exploratory Data Analysis (EMSCAD)
- **Source:** Employment Scam Aegean Dataset (`dataset/fake_job_postings.csv`, read-only).
- **Dimensions:** `17,880` rows × `18` columns (`17,014` legitimate `0`, `866` fraudulent `1`; `4.84%` positive class, `19.65:1` class imbalance).
- **Key Phase 2 Findings (Development Split Only, `14,304` Rows):**
  - **Duplicate Leakage Risk:** `330` cleaned exact duplicates and `921` multi-posting normalized `(title, description)` groups (`3,388` rows, max group size `401`, `0` conflicting label groups).
  - **EMSCAD Anonymization Tokens:** `6,503` rows contain `#URL_...#`, `#EMAIL_...#`, and `#PHONE_...#` placeholders that do not appear in real user-pasted circulars.
  - **Missingness & Metadata Signals:** Missing `company_profile` (`17.63%` vs. `1.95%` fraud, `r = +0.2835`) and `has_company_logo = 0` (`15.43%` vs. `2.02%` fraud, `r = -0.2547`) strongly correlate with fraud; fraudulent postings also have shorter combined text (median `242` vs. `360` words).

---

## 3. Data Preprocessing & Leakage-Aware Splitting
- **Shared Cleaning (`ml/preprocessing.py`):** Decodes HTML entities, strips markup defensively, collapses whitespace, and normalizes both EMSCAD placeholders and real-world URLs, emails, and phone numbers into shared canonical tokens (`tok_url`, `tok_email`, `tok_phone`) while preserving letter casing and punctuation for lexical statistics.
- **Group-Aware Splitting (`ml/splitting.py`):** Deterministic 16-char SHA-1 hashes of normalized `(title, description)` serve as group IDs for `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)`:
  - **Development:** `14,304` rows (`80.0%`, `693` fraud, `4.8448%`)
  - **Held-Out Test:** `3,576` rows (`20.0%`, `173` fraud, `4.8378%`)
  - **Cross-Split Group Overlap:** `0`

---

## 4. Feature Engineering & Training-Serving Skew Prevention (`ml/features.py`)
To prevent false metadata penalties when users paste raw circulars without logo/screening metadata:
- **Quick Scan Pipeline (`40,010` sparse non-negative features):** `combined_text` TF-IDF (`ngram_range=(1,2)`, `sublinear_tf=True`, `min_df=2`, `max_features=40000`) + `MaxAbsScaler`-scaled structural text statistics (`char_len`, `word_count`, `avg_word_len`, `uppercase_ratio`, `digit_ratio`, `exclamation_count`, `currency_count`, `url_token_count`, `email_token_count`, `phone_token_count`). Invariant to unavailable metadata.
- **Detailed Scan Pipeline (`46,255` sparse non-negative features):** Adds `title` TF-IDF (`max_features=6000`), missingness flags, binary flags (`telecommuting`, `has_company_logo`, `has_questions`), and sparse `OneHotEncoder(handle_unknown="ignore", min_frequency=5)` categoricals.
- All sparse features remain strictly non-negative (`>= 0`) for `MultinomialNB` compatibility and are fitted exclusively inside training folds.

---

## 5. Model Comparison, Hyperparameter Tuning, Calibration & Thresholding
- **5-Fold Grouped CV (`ml/train.py`):** Evaluated `DummyClassifier`, `LogisticRegression`, `MultinomialNB`, `LinearSVC`, `RandomForest`, and calibrated soft `VotingClassifier` on `dev_df`. Ranked by mean **Average Precision (AP)**, `LinearSVC` placed #1 in both Detailed (`0.8799`) and Quick (`0.8723`) modes.
- **Tuning (`ml/tune.py`):** Searched `C in [0.1, 0.5, 1, 2, 5, 10]` and `class_weight in [None, "balanced"]` for `LinearSVC` and `LogisticRegression` using cached fold sparse matrices. Unweighted `LinearSVC (C=1.0)` achieved top CV AP (`0.8820` Detailed, `0.8798` Quick).
- **Calibration & Thresholds:** Applied inner 3-fold group-disjoint Platt sigmoid calibration on OOF dev predictions (`Brier = 0.01425` Detailed, `0.01375` Quick) and selected `max_recall_prec_085` operating thresholds: **`0.4002`** (Detailed) and **`0.2985`** (Quick).

---

## 6. Final Held-Out Test Evaluation & Explainable AI (`ml/evaluate.py`, `ml/explain.py`)
Evaluated once on `3,576` unseen test rows (`173` fraud):
- **Detailed Scan:** AP `0.8979`, ROC-AUC `0.9859`, Fraud F1 `0.8173`, Precision `0.8800`, Recall `0.7630`, Brier `0.01272`, Latency `0.6651 ms/job`, CM `[[3385, 18], [41, 132]]`.
- **Quick Scan:** AP `0.9149`, ROC-AUC `0.9852`, Fraud F1 `0.8653`, Precision `0.8580`, Recall `0.8728`, Brier `0.01072`, Latency `0.7195 ms/job`, CM `[[3378, 25], [22, 151]]`.
- **Explainable AI:** Computes exact local linear margin contributions $c_j = x_j \cdot \bar{w}_j$ averaged across the 5 calibrated base estimators, verified to match decision margins (`reconstructed_margin == mean_linear_margin`), and highlights matching spans directly in user text.

---

## 7. Hybrid Contextual Warning Engine (`ml/warnings.py`)
Because professionally written advance-fee or equipment-vendor scams can receive low statistical ML scores, an independent 12-rule sentence-level detector screens for upfront fees, mandatory pre-onboarding/vendor equipment purchases, spend-first reimbursements, pre-offer banking requests, sensitive PII, crypto/wire/gift-card payments, guaranteed no-interview hiring, unrealistic pay, messaging-app hiring, urgent payment pressure, and check-forwarding schemes—using negation and post-hire payroll guards. Outputs combine into a separate **Overall Safety Assessment** (`High concern`, `Review recommended`, `Low concern`) with explicit ML/rule disagreement notes without ever distorting ML probabilities.

---

## 8. System Architecture
- **Backend:** FastAPI + Pydantic v2 + SQLAlchemy + SQLite (`backend/jobshield.db`), loading `.joblib` pipelines once at startup and serving 9 REST endpoints (`/api/health`, `/api/predict`, `/api/models`, `/api/metrics`, `/api/analytics`, `/api/history*`).
- **Frontend:** React 18 + TypeScript + Vite 6 + Tailwind CSS + Recharts + Framer Motion across 7 responsive pages (Home, Scanner, Results, Analytics, Performance, History, About).

---

## 9. Limitations & Future Work
- **Dataset Era & Language:** EMSCAD (2012–2014, English) predates modern AI-authored scams and non-English postings.
- **Automated Browser QA:** Chrome DevTools MCP could not initialize under Node `v20.18.0` (`20.19+` required); manual/visual browser verification or Node upgrade is recommended.
- **Future Improvements:** Transformer fine-tuning (e.g., DistilBERT/DeBERTa) for semantic nuance, domain-age/WHOIS verification tools, and continual feedback labeling with periodic recalibration.
