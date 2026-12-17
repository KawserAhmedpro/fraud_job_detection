# JobShield AI — Architecture & Engineering Decisions

This log records key technical decisions, alternatives considered, and rationale to preserve consistency across phases and context resets.

---

## ADR-001: Leakage-Free Group-Aware Splitting
- **Context:** Phase 0 inspection revealed 281 exact duplicate rows (excluding `job_id`) and 2,247 duplicate `(title, description)` pairs out of 17,880 rows in EMSCAD.
- **Decision:** Group postings by a normalized content signature (e.g., normalized `title` + `description` hash, and inspect near-duplicates in Phase 2) before splitting into ~80% development and ~20% held-out test sets using group-aware stratified splitting (`StratifiedGroupKFold` / group-preserving stratified holdout). Use `StratifiedGroupKFold` inside all development cross-validation folds.
- **Rationale:** Standard stratified random splitting leaks identical job text across train/validation/test folds, artificially inflating precision, recall, and AUC.
- **Consequences:** Held-out test metrics will honestly reflect generalization to unseen job postings.

---

## ADR-002: Avoiding Training-Serving Skew Between Quick Scan & Detailed Scan
- **Context:** EMSCAD contains structured metadata (`has_company_logo`, `has_questions`, `telecommuting`, `employment_type`, `industry`, `function`, `salary_range`, `company_profile`), whereas **Quick Scan** accepts a single pasted job circular where structured metadata (especially `has_company_logo` and `has_questions`) is unavailable.
- **Decision:** Evaluate and support a **dual-pipeline or text-core architecture**:
  1. **Full Metadata + Text Pipeline** (used when structured fields are supplied in **Detailed Scan**; missing optional fields treated explicitly as `"missing"` / `0` indicator without inventing `has_company_logo` when unknown).
  2. **Text-Only / Circular Pipeline** (used by **Quick Scan** when only a raw pasted circular is supplied, trained exclusively on features derivable from raw circular text + derived text-structure/presence indicators).
  *(Exact trade-off — two specialized calibrated pipelines sharing the same `ml/preprocessing.py` and split indices vs. a single unified pipeline with explicit `"unknown"` states — will be empirically validated in Phase 3/4 so neither mode suffers training-serving skew.)*
- **Rationale:** Feeding default `has_company_logo=0` during Quick Scan when EMSCAD `0` actually means "employer had no logo" (a strong fraud signal in EMSCAD) would falsely bias every pasted circular toward high fraud risk!
- **Consequences:** Zero silent feature distortion between EMSCAD training rows and live pasted circulars.

---

## ADR-003: Canonical Normalization of EMSCAD Anonymization Tokens
- **Context:** 6,503 EMSCAD rows contain anonymization tokens such as `#URL_<hash>#`, `#EMAIL_<hash>#`, and `#PHONE_<hash>#`. Real-world pasted job circulars contain actual URLs (`https://...`), emails (`name@domain.com`), and phone numbers.
- **Decision:** In `ml/preprocessing.py`, normalize both EMSCAD placeholders (`#URL_[^#]*#`, `#EMAIL_[^#]*#`, `#PHONE_[^#]*#`) and real-world URLs, emails, and phone numbers into shared canonical tokens (`tok_url`, `tok_email`, `tok_phone`) plus explicit numeric count/presence features, and check whether EMSCAD-specific artifact leakage remains.
- **Rationale:** Without normalization, the model could overfit to EMSCAD token formatting (`url_`, hex hashes) that never occurs in live user inputs.

---

## ADR-004: Class Imbalance Strategy Without High-Dimensional Sparse SMOTE
- **Context:** Target `fraudulent` is 4.84% positive (866 vs 17,014). Applying SMOTE naively to 10,000+ dimensional sparse TF-IDF matrices creates synthetic points in sparse space, wastes memory, and violates pipeline hygiene if not strictly inside folds.
- **Decision:** Use `class_weight="balanced"` (or tuned weights), algorithm-native priors/alphas (`MultinomialNB`), probability calibration (`CalibratedClassifierCV` / Platt scaling / isotonic on CV folds), and threshold optimization on out-of-fold validation predictions maximizing fraudulent-class F1 / F-beta / PR-AUC.
- **Rationale:** Mathematically sound for high-dimensional sparse NLP, fast, deterministic, and compatible with linear explainability.

---

## ADR-005: Mathematically Valid Explainability + Separate Rule-Based Warning Flags
- **Context:** Faculty evaluation requires transparent, non-fabricated XAI.
- **Decision:**
  - **Model Explanations (`ml/explain.py`):** For the deployed linear/calibrated linear model (or linear base estimator), compute exact local feature contributions $c_j = x_j \cdot w_j$ using the transformed sparse TF-IDF/metadata feature vector $x$ and learned model coefficients $w$. Map top positive (fraud-increasing) and negative (fraud-decreasing) features back to human-readable tokens/n-grams and highlight matching spans in the input text. (If a tree/voting ensemble wins, use linear-model surrogate/decomposition or feature-group permutation/TreeExplainer as appropriate—preferring a high-performing calibrated linear model or transparent Voting/Linear winner where exact $x_j \cdot w_j$ attributions apply directly.)
  - **Independent Warning Flags (`ml/warnings.py`):** Maintain an explicitly separate rule-based detector for common scam indicators (e.g., upfront fee/payment requests, personal Gmail/WhatsApp/Telegram contact asks, unrealistic guaranteed daily pay, urgent wire/crypto requests) labeled clearly in UI/API as **"Independent Heuristic Warning Indicators"** — never blended into the ML probability or presented as ML feature weights.

---

## ADR-006: Technology Stack & Local Persistence
- **Backend:** FastAPI + Pydantic v2 + SQLAlchemy + SQLite (`backend/jobshield.db`) + Uvicorn.
- **Frontend:** React 18 + TypeScript + Vite 6 + Tailwind CSS 3.4 + Recharts + Lucide React + Framer Motion.
- **Node 20.18 Compatibility:** Current workspace runs Node `v20.18.0`, which is below Vite 7's `>=20.19` / `>=22.12` engine requirement. Pinned Vite `^6.3.5` (compatible with Node `^20.0.0`) in `frontend/package.json`; upgrading to Node 20.19+ or 22 LTS is recommended only if migrating to Vite 7+.
- **Justification:** TypeScript across frontend + Pydantic on backend minimizes integration bugs under a 2-day deadline; SQLite requires zero external server setup on Windows.

---

## ADR-007: Phase 2 Grouping & Placeholder Normalization Verified
- **Grouping:** Deterministic SHA-1 over normalized `(title, description)` yielded 15,413 unique content groups (921 multi-posting groups, max size 401, **0 conflicting label groups**).
- **Split:** `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` Fold 0 produced an exact 80.0%/20.0% split (`14,304` dev / `3,576` test) with `0` group overlap and nearly identical fraud rates (`4.8448%` vs `4.8378%`).
- **Impersonation Pattern Note:** Top dev fraud bigrams include recurring impersonated entity strings (`aker solutions`, `aptitude staffing`) alongside generic scam markers (`data entry`, `work home`, `signing bonus`); Phase 3/4 must monitor generalization beyond entity names.

---

## ADR-008: Phase 5 & 6 Final Model & Threshold Selection
- **Selected Estimator:** `LinearSVC(C=1.0, class_weight=None)` wrapped in 5-fold group-disjoint Platt sigmoid `CalibratedClassifierCV` for both `detailed` (`46,255` features) and `quick` (`40,010` features). Unweighted `LinearSVC` outperformed `class_weight="balanced"` on mean Average Precision (`0.8820` vs `0.8799` Detailed; `0.8798` vs `0.8723` Quick) while improving probability calibration (`Brier = 0.01425` / `0.01375`).
- **Operating Thresholds (`max_recall_prec_085` on OOF Dev):** `0.4002` (Detailed) and `0.2985` (Quick), maximizing fraud recall while maintaining OOF precision `>= 0.85`.
- **Risk Tier Boundaries:** `Low` (`prob < 0.25`), `Moderate` (`0.25 <= prob < selected_threshold`), `High` (`prob >= selected_threshold`).
