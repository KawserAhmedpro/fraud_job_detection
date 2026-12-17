# JobShield AI — Project Context

## 1. Project Overview
**Title:** JobShield AI — An Explainable Machine Learning-Based Fake Job Posting Detection System  
**Context:** University semester-level Machine Learning & Full-Stack Engineering project evaluated live in front of faculty.  
**Timeline:** ~2 days (48 hours), structured into 12 tracked phases (Phases 0–12).  
**Primary Objective:** Analyze manually entered job information or complete pasted job circulars using trained Machine Learning and NLP models, returning a fraud risk score, classification, risk level, mathematically valid local feature explanations, independent warning indicators, interactive analytics, model performance visualizations, and persistent prediction history.

---

## 2. Ground-Truth Dataset Summary (EMSCAD)
- **File:** `dataset/fake_job_postings.csv` (READ-ONLY — never modify or overwrite)
- **File Size:** 50,061,601 bytes (~47.74 MB)
- **SHA-256:** `59253295129d8b6a27607f9904f7d4ddf4dbb0ee35e079c7eb51b58b5e62bf60`
- **Dimensions:** 17,880 rows × 18 columns
- **Unique `job_id`:** 17,880 (identifier only — must be dropped before modeling)

### Target Distribution (`fraudulent`)
| Class | Label | Count | Percentage |
|---|---|---:|---:|
| Legitimate | `0` | 17,014 | 95.16% |
| Fraudulent | `1` | 866 | 4.84% |
- **Class Imbalance Ratio:** ~19.65 : 1 (requires stratified/group-aware splitting, class-weighted or balanced objectives, PR-AUC / F1 / Recall-oriented evaluation, and threshold tuning on out-of-fold validation predictions).

### Schema, Missingness & Cardinality
| Column | Type (Observed) | Missing / Empty | Non-Empty | Unique (Non-Empty) | Notes |
|---|---|---:|---:|---:|---|
| `job_id` | Integer ID | 0 | 17,880 | 17,880 | Drop (identifier) |
| `title` | Text | 0 | 17,880 | — | Core text input |
| `location` | Categorical / Text | 346 (1.9%) | 17,534 | 2,990 | Parse country/state/city or high-card handling |
| `department` | Categorical / Text | 11,547 (64.6%) | 6,327 | 1,276 | High missingness |
| `salary_range` | Text / Range | 15,012 (84.0%) | 2,868 | 874 | High missingness; presence indicator useful |
| `company_profile` | Long Text | 3,308 (18.5%) | 14,572 | — | Strong legitimacy signal when present |
| `description` | Long Text | 0 (1 whitespace-only) | 17,880 | — | Core text input |
| `requirements` | Long Text | 2,694 (15.1%) | 15,186 | — | Core text input |
| `benefits` | Long Text | 7,206 (40.3%) | 10,674 | — | Moderate missingness |
| `telecommuting` | Binary (`0`/`1`) | 0 | 17,880 | 2 | `0`: 17,113, `1`: 767 |
| `has_company_logo` | Binary (`0`/`1`) | 0 | 17,880 | 2 | `1`: 14,220, `0`: 3,660 |
| `has_questions` | Binary (`0`/`1`) | 0 | 17,880 | 2 | `0`: 9,088, `1`: 8,792 |
| `employment_type` | Categorical | 3,471 (19.4%) | 14,409 | 5 | Low cardinality |
| `required_experience` | Categorical | 7,050 (39.4%) | 10,830 | 7 | Low cardinality |
| `required_education` | Categorical | 8,105 (45.3%) | 9,775 | 13 | Moderate cardinality |
| `industry` | Categorical | 4,903 (27.4%) | 12,977 | 131 | Medium-high cardinality |
| `function` | Categorical | 6,455 (36.1%) | 11,425 | 37 | Medium cardinality |
| `fraudulent` | Binary Target (`0`/`1`) | 0 | 17,880 | 2 | Target variable |

### Critical Dataset Findings (Observed in Phase 0)
1. **Duplicate & Near-Duplicate Leakage Risk:**
   - 281 exact duplicate rows (excluding `job_id`) across 246 duplicate groups.
   - 2,247 duplicate `(title, description)` rows! Standard random `train_test_split` would leak identical job descriptions across train and test sets, artificially inflating metrics. Group-aware splitting is mandatory.
2. **EMSCAD Anonymization Placeholders (`#URL_...#`, `#EMAIL_...#`, `#PHONE_...#`):**
   - 6,503 rows contain EMSCAD placeholder tokens (e.g., `#URL_...#`, `#EMAIL_...#`, `#PHONE_...#`).
   - Real-world pasted job circulars contain actual URLs, emails, and phone numbers—not EMSCAD hex-hashed placeholders. Both training data and serving inputs must normalize URLs/emails/phones into unified canonical tokens (or inspectable indicators) to avoid training-serving skew.
3. **HTML Tags:**
   - 0 rows matched `<tag>` patterns in the raw CSV, though HTML entities or markup may still appear in real user-pasted circulars, so defensive HTML/whitespace normalization is retained.

---

## 3. Environment Compatibility Report (Windows)
- **OS:** Windows (PowerShell 5.1)
- **Python:** `3.13.0` (`pip 26.2.1`, `venv` module available)
- **Node.js:** `v20.18.0`
- **npm:** `10.8.2`
- **Git:** `2.47.0.windows.2`
- **Compatibility Notes:**
  - Python 3.13 is recent; Phase 1 must verify prebuilt wheels install cleanly for `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `seaborn`, `fastapi`, `pydantic`, `sqlalchemy`, `uvicorn`, `jupyter`, and `pytest` inside a local `.venv`.
  - Node.js 20.18 + npm 10.8 fully support Vite + React + Tailwind CSS + Recharts + Framer Motion + Lucide React.

---

## 4. Proposed Modular Folder Structure
```text
JobShield-AI/
├── dataset/
│   └── fake_job_postings.csv          # Original EMSCAD dataset (READ-ONLY)
├── ml/
│   ├── __init__.py
│   ├── config.py                      # Paths, seeds, feature/model constants
│   ├── preprocessing.py               # Deterministic text cleaning & URL/email/phone normalization
│   ├── splitting.py                   # Group-aware stratified split & CV helpers
│   ├── features.py                    # Scikit-learn ColumnTransformer, TF-IDF, metadata & text stats
│   ├── train.py                       # Baseline + candidate model training & CV evaluation
│   ├── tune.py                        # Hyperparameter tuning, calibration, threshold optimization
│   ├── evaluate.py                    # Final held-out test evaluation & plot generation
│   ├── explain.py                     # Local linear/model feature attribution & phrase highlighting
│   └── warnings.py                    # Independent rule-based warning flag detector (clearly separated)
├── notebooks/
│   └── 01_emscad_eda_and_modeling.ipynb  # Clean executable academic notebook importing ml/ modules
├── artifacts/                         # Persisted trained pipelines, thresholds, metadata, metrics JSON
│   ├── model_pipeline.joblib
│   ├── quick_scan_pipeline.joblib     # (If dual-mode / graceful metadata fallback is used; see DECISIONS.md)
│   ├── model_metadata.json
│   ├── metrics_summary.json
│   └── plots/                         # EDA + ROC/PR/Confusion Matrix PNGs
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py                    # FastAPI app, lifespan model loading, CORS, routers
│   │   ├── core/
│   │   │   ├── config.py              # Settings, DB URL, CORS origins, input limits
│   │   │   └── logging_config.py      # Structured logging (never logging sensitive raw inputs)
│   │   ├── db/
│   │   │   ├── database.py            # SQLAlchemy engine & session dependency
│   │   │   └── models.py              # ORM models (PredictionRecord)
│   │   ├── schemas/
│   │   │   ├── predict.py             # Request/response Pydantic schemas
│   │   │   ├── analytics.py           # Dashboard & metrics response schemas
│   │   │   └── history.py             # History pagination/filter schemas
│   │   ├── services/
│   │   │   ├── predictor.py           # Inference, risk tiering, explainability, warning flags
│   │   │   ├── model_registry.py      # Reads model_metadata.json & metrics_summary.json
│   │   │   └── history_service.py     # CRUD & aggregation queries
│   │   └── api/
│   │       └── routes.py              # /api/health, /api/predict, /api/models, /api/metrics, /api/analytics, /api/history*
│   ├── jobshield.db                   # SQLite database (gitignored, auto-initialized)
│   └── requirements.txt
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   ├── tsconfig.json
│   ├── tailwind.config.js
│   └── src/
│       ├── api/                       # Typed API client & hooks
│       ├── components/                # Layout, Navbar, RiskGauge, PhraseHighlighter, Charts, States
│       ├── pages/                     # 7 pages: Landing, Scanner, Results, Analytics, Performance, History, About
│       ├── types/                     # TypeScript interfaces matching backend schemas
│       └── App.tsx
├── tests/
│   ├── ml/                            # Preprocessing, leakage check, explainability, artifact tests
│   └── backend/                       # FastAPI endpoint, validation, DB CRUD integration tests
├── docs/
│   ├── ARCHITECTURE.md
│   ├── ML_METHODOLOGY.md
│   ├── API_SPEC.md
│   ├── TESTING.md
│   └── VIVA_NOTES.md
├── scripts/
│   ├── run_ml_pipeline.ps1
│   ├── start_backend.ps1
│   └── start_frontend.ps1
├── requirements.txt                   # Root unified Python dependencies (ML + Backend + Testing)
├── README.md
├── PROJECT_CONTEXT.md
├── ROADMAP.md
├── PROGRESS.md
└── DECISIONS.md
```

---

## 5. Key Constraints & Non-Negotiables
1. Original dataset (`dataset/fake_job_postings.csv`) must NEVER be modified.
2. Zero fabricated metrics, charts, explanations, or predictions.
3. No training-serving skew: shared `ml/` preprocessing & feature code used by notebook, training scripts, and FastAPI backend.
4. No data leakage: group-aware splitting prevents duplicate/near-duplicate postings from appearing in both development and held-out test sets; all vectorizers/scalers/imputers fitted only inside training folds.
5. Clear separation between **ML model-derived explanations** (coefficients × transformed feature values) and **independent rule-based warning indicators**.
6. Honest framing of outputs: display calibrated probability / risk score with explicit academic disclaimer rather than claiming absolute real-world fraud proof.
7. Runs 100% locally on Windows without paid external APIs.
