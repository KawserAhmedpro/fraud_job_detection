# JobShield AI — Implementation Roadmap & Acceptance Criteria

## Timeline Strategy (~2 Days)
- **Day 1 (Phases 1–6):** Environment setup, rigorous EDA, leakage-safe splitting, NLP feature engineering, model comparison, tuning, calibration, threshold selection, final held-out evaluation, explainability module, and Jupyter notebook.
- **Day 2 (Phases 7–12):** FastAPI backend, SQLite persistence, React + Tailwind + TypeScript frontend (all 7 pages), end-to-end integration, automated + browser testing, and academic documentation/viva notes.

---

## Phase-by-Phase Plan & Acceptance Criteria

### Phase 0: Project Planning and Architecture (Current)
- **Scope:** Inspect workspace, dataset schema/dimensions/duplicates, tool versions; assess feasibility & risks; design modular architecture; create `PROJECT_CONTEXT.md`, `ROADMAP.md`, `PROGRESS.md`, `DECISIONS.md`.
- **Acceptance Criteria:**
  - Dataset verified untouched (`SHA-256` recorded).
  - Tool versions verified (`Python 3.13`, `Node 20.18`, `npm 10.8`).
  - All 4 project memory files created with concrete acceptance criteria, risk analysis, and MVP vs optional scope.

### Phase 1: Environment Setup and Project Structure
- **Scope:** Create `.venv`, verify wheel installations for Python 3.13 (`requirements.txt`), scaffold modular directories (`ml/`, `backend/`, `frontend/`, `tests/`, `artifacts/`, `notebooks/`, `docs/`, `scripts/`), initialize `.gitignore`, and scaffold Vite + React + TypeScript + Tailwind frontend.
- **Acceptance Criteria:**
  - `.venv` activates cleanly on Windows and imports all required ML/Backend libraries without build errors.
  - Frontend dev build (`npm run build`) succeeds on baseline scaffold.
  - Folder structure matches `PROJECT_CONTEXT.md` and `dataset/fake_job_postings.csv` remains unmodified.

### Phase 2: Dataset Analysis, Cleaning and EDA
- **Scope:** Build `ml/config.py`, `ml/preprocessing.py`, and `ml/splitting.py`; run comprehensive EDA script & populate EDA sections of `notebooks/01_emscad_eda_and_modeling.ipynb`; generate EDA charts in `artifacts/plots/`.
- **Acceptance Criteria:**
  - EDA covers shape, schema, missingness, class imbalance, text lengths, duplicates, categorical distributions, top n-grams, and correlation/association analysis.
  - Deterministic text normalization handles HTML entities, whitespace, and EMSCAD placeholders (`#URL_...#`, `#EMAIL_...#`, `#PHONE_...#`) uniformly for training and serving.
  - Group-aware stratified split (~80% dev / ~20% held-out test) verified with zero `(title, description)` or exact-content leakage across splits.
  - Test set saved/indexed as untouched holdout until Phase 6.

### Phase 3: NLP and Feature Engineering
- **Scope:** Build `ml/features.py` using Scikit-learn `Pipeline` and `ColumnTransformer` (TF-IDF word unigrams/bigrams, optional char n-grams tested cleanly, text length/structure statistics, missing-value indicators, categorical encodings). Design dual-mode or graceful Quick Scan vs Detailed Scan compatibility so pasted circulars work without training-serving skew.
- **Acceptance Criteria:**
  - Feature pipeline fits exclusively on training data without touching test data.
  - Both Quick Scan (text-only/minimal fields) and Detailed Scan (text + metadata) inputs transform cleanly into valid sparse feature matrices.
  - Unit tests verify shape consistency, missing field handling, and zero target leakage.

### Phase 4: Model Training and Cross Validation
- **Scope:** Build `ml/train.py` to run StratifiedGroupKFold (or Group-aware Stratified CV) on development set only across:
  1. `DummyClassifier` (baseline)
  2. `LogisticRegression` (with balanced/tuned class weights)
  3. `MultinomialNB` (with compatible non-negative features)
  4. `LinearSVC` (with `CalibratedClassifierCV` for probability support)
  5. `RandomForestClassifier` (dimensionality-compatible or SVD/top-k feature path)
  6. `VotingClassifier` (soft/calibrated ensemble if computationally practical)
- **Acceptance Criteria:**
  - All 6 models evaluated using identical CV folds on development data only.
  - CV mean and standard deviation logged for Accuracy, Precision, Recall, F1, ROC-AUC, Average Precision (PR-AUC), fit time, and inference latency.
  - No held-out test data used during model training or comparison.

### Phase 5: Hyperparameter Tuning and Threshold Selection
- **Scope:** Build `ml/tune.py` to run `RandomizedSearchCV` / `GridSearchCV` on top candidate models (focusing on fraudulent-class F1, Recall, and PR-AUC), apply probability calibration where appropriate, and optimize decision threshold using out-of-fold validation predictions.
- **Acceptance Criteria:**
  - Tuned hyperparameters and selected threshold derived strictly from development/OOF predictions.
  - Calibration quality assessed (e.g., Brier score / reliability check).
  - Best model configuration documented in `DECISIONS.md` and saved for final evaluation.

### Phase 6: Final Evaluation and Explainable AI
- **Scope:** Build `ml/evaluate.py` and `ml/explain.py` (plus `ml/warnings.py` for independent rule-based red flags). Evaluate tuned models ONCE on the held-out test set. Generate ROC curve, PR curve, Confusion Matrix, Classification Report, and model comparison JSON/plots. Persist `model_pipeline.joblib`, `quick_scan_pipeline.joblib` (if applicable), `model_metadata.json`, and `metrics_summary.json`. Complete `notebooks/01_emscad_eda_and_modeling.ipynb` and execute top-to-bottom.
- **Acceptance Criteria:**
  - Validation metrics vs final held-out test metrics clearly separated in `metrics_summary.json`.
  - Explainability produces mathematically valid local contributions (transformed feature value × coefficient for linear models) showing fraud-increasing and fraud-decreasing terms/phrases.
  - Independent warning indicators strictly separated from ML explanation attributions.
  - Notebook runs cleanly end-to-end without errors.

### Phase 7: FastAPI Backend
- **Scope:** Implement modular FastAPI service (`backend/app/`) with startup model loading, Pydantic validation, input length limits, CORS, safe logging, and endpoints: `GET /api/health`, `POST /api/predict`, `GET /api/models`, `GET /api/metrics`, `GET /api/analytics`.
- **Acceptance Criteria:**
  - Startup loads persisted Joblib artifacts once (no retraining per request).
  - `POST /api/predict` supports both Quick Scan and Detailed Scan payloads, returning calibrated risk score, class, risk level, model explanations, highlighted phrases, independent warning flags, and disclaimer.
  - Malformed or oversized payloads return proper HTTP 422/400 validation errors.

### Phase 8: Frontend Development
- **Scope:** Implement dark-themed SaaS UI (`JobShield AI`) in React + TypeScript + Tailwind CSS + Recharts + Framer Motion + Lucide React across all 7 pages:
  1. Landing Page
  2. Job Scanner (Quick Scan + Detailed Scan + examples + validation)
  3. Prediction Results (animated risk gauge, phrase highlights, feature contributions, independent warnings, recommendations, disclaimer)
  4. Analytics Dashboard
  5. Model Performance
  6. Prediction History
  7. About & Methodology
- **Acceptance Criteria:**
  - All 7 pages implemented with responsive dark navy/charcoal + emerald/teal + semantic risk colors (red/amber/green).
  - No non-functional buttons, placeholder metrics, or broken layouts.
  - Clean empty states on Analytics and History pages.

### Phase 9: Database and Prediction History
- **Scope:** Implement SQLAlchemy + SQLite (`backend/jobshield.db`) persistence, prediction storage on `/api/predict`, real DB-backed `/api/analytics`, and history endpoints (`GET /api/history`, `GET /api/history/{id}`, `DELETE /api/history/{id}`, `DELETE /api/history`) with search, filter, sort, pagination, and confirmation flows.
- **Acceptance Criteria:**
  - Predictions persist across backend restarts.
  - Analytics aggregates (`total`, `fraudulent`, `legitimate`, `avg_risk_score`, distribution, trends, recent) match actual DB rows 100%.
  - Individual delete and bulk clear work cleanly with confirmation in UI.

### Phase 10: Frontend-Backend Integration
- **Scope:** Connect all 7 frontend pages to live FastAPI endpoints; ensure chart rendering (`Model Performance` curves/confusion matrix, `Analytics` live charts), error banners, loading skeletons, and URL/state navigation (e.g., opening a past record in Results view) work seamlessly.
- **Acceptance Criteria:**
  - Live prediction flow from Quick Scan and Detailed Scan renders real backend ML results and persists to History and Analytics.
  - Model Performance page renders actual experiment metrics and curves from `/api/models` and `/api/metrics`.

### Phase 11: Testing, Debugging and Optimization
- **Scope:** Write and run comprehensive `pytest` suite (ML unit tests, leakage checks, API integration tests, DB CRUD tests), frontend build/typecheck, and live browser verification across all 7 pages.
- **Acceptance Criteria:**
  - All `pytest` tests pass without skipped assertions.
  - `tsc` / `vite build` passes with zero errors.
  - Browser end-to-end walkthrough verifies Quick Scan, Detailed Scan, Results, Analytics, Model Performance, History CRUD, and About pages.

### Phase 12: Documentation and Final Delivery
- **Scope:** Finalize `README.md`, `docs/ARCHITECTURE.md`, `docs/ML_METHODOLOGY.md`, `docs/API_SPEC.md`, `docs/TESTING.md`, `docs/VIVA_NOTES.md`, Windows startup scripts, and final `PROGRESS.md` audit.
- **Acceptance Criteria:**
  - Fresh setup & startup instructions verified on Windows.
  - Viva Q&A notes cover dataset leakage prevention, class imbalance, calibration, threshold selection, and explainability math.
  - All project tracking docs updated to final state.

---

## Essential vs. Optional Scope (Two-Day Deadline)

### Essential Features (Must Deliver — Core Academic & Engineering Rubric)
1. Leakage-free, reproducible ML pipeline (`LogisticRegression`, `MultinomialNB`, `LinearSVC`, `RandomForest`, `DummyClassifier`, `VotingClassifier`) with group-aware split, CV, tuning, calibration, and threshold optimization.
2. Dual-input compatibility (Quick Scan pasted circular + Detailed Scan structured fields) with zero training-serving skew.
3. Mathematically valid local linear explainability + phrase highlighting + strictly separated rule-based warning indicators.
4. Executed Jupyter Notebook + standalone modular `ml/` scripts + persisted Joblib/JSON artifacts + evaluation plots.
5. Modular FastAPI backend with all 9 required endpoints + SQLite persistence + Pydantic validation.
6. All 7 React frontend pages with polished dark SaaS UI, live analytics from SQLite, actual experiment metrics/curves, and full history management.
7. Automated `pytest` suite + browser verification + complete academic documentation & viva notes.

### Optional / Stretch Features (Only If Ahead of Schedule)
1. Character n-gram ablation comparison (add if CV proves clear PR-AUC gain within reasonable RAM/latency budget).
2. Exportable JSON/Markdown analysis report button on the Prediction Results page.
3. Dark/high-contrast print summary view for faculty live demo handouts.
4. Optional batch CSV test preview tool (strictly secondary, do not compromise core polish).
