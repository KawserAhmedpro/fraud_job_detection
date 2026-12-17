---
title: JobShield AI
emoji: 🛡️
colorFrom: blue
colorTo: teal
sdk: docker
app_port: 7860
pinned: false
---

# JobShield AI — Explainable Fake Job Posting Detection System

JobShield AI is a full-stack Machine Learning, NLP, and Explainable AI web application built to analyze job circulars and structured postings for potential recruitment fraud. It combines calibrated linear text classification (`LinearSVC` + Platt sigmoid calibration) with transparent local feature margin explanations (`x_j * w_j`) and sentence-level contextual rule warnings.

---

## Key Features
- **Dual-Mode Scanner:**
  - **Quick Scan:** Evaluates pasted job circular text using a dedicated text-only pipeline (`40,010` sparse features) to prevent missing-metadata bias.
  - **Detailed Scan:** Incorporates structured metadata (`company_profile`, `has_company_logo`, `has_questions`, `industry`, `employment_type`, `salary_range`, etc.) across `46,255` sparse features.
- **Calibrated ML + Contextual Hybrid Assessment:** Preserves untouched Platt-calibrated ML probabilities and decision thresholds (`29.85%` Quick, `40.02%` Detailed) while flagging high-severity advance-fee, equipment-purchase, and pre-offer banking patterns in a separate **Overall Safety Assessment** (`High concern` / `Review recommended` / `Low concern`) with explicit ML/rule disagreement notes.
- **Explainable AI:** Displays an animated risk gauge, influential phrase highlighting in submitted text, positive/negative linear margin contributions, and actionable verification guidance.
- **Live Analytics & History:** Local SQLite persistence (`backend/jobshield.db`) with search, filters, sorting, pagination, optional privacy toggle (`save_history`), and real-time Recharts dashboards.

---

## Project Structure
```text
JobShield-AI/
├── dataset/fake_job_postings.csv          # Original EMSCAD dataset (read-only)
├── ml/                                     # Shared cleaning, grouped splitting, features, CV, tuning, eval, XAI, warnings
├── notebooks/01_emscad_eda_and_modeling.ipynb
├── artifacts/                              # Saved Joblib pipelines, metadata, metrics JSON, plots
├── backend/app/                            # Modular FastAPI + SQLAlchemy + SQLite REST API
├── frontend/                               # React 18 + TypeScript + Vite 6 + Tailwind CSS + Recharts + Framer Motion
├── tests/                                  # Pytest ML & isolated API/DB integration tests
├── docs/API_SPEC.md                        # Backend endpoint contracts
├── start_jobshield.bat                     # One-click Windows launcher
├── PROJECT_REPORT.md / FINAL_RESULTS.md / VIVA_PREPARATION.md / DEMO_GUIDE.md
└── requirements.txt
```

---

## Windows Installation & Setup

### Prerequisites
- **Python 3.13** (`3.11+` compatible)
- **Node.js `20.18+`** and **npm `10.8+`** (Note: `vite@^6.3.5` is pinned for Node `20.18` compatibility; Node `20.19+` or `22 LTS` is required only for `chrome-devtools-mcp` or Vite 7+)

### 1. Python Environment Setup
```powershell
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Frontend Setup
```powershell
cd frontend
npm install
cd ..
```

### 3. One-Click Startup (Windows)
Double-click [start_jobshield.bat](start_jobshield.bat) or run from terminal:
```powershell
.\start_jobshield.bat
```
This launches:
- **Web Application:** http://127.0.0.1:5173/
- **Backend API & Swagger Docs:** http://127.0.0.1:8000/docs

### Manual Startup (Alternative)
Terminal 1 (Backend):
```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```
Terminal 2 (Frontend):
```powershell
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## Verification Commands
```powershell
# Run ML + isolated Backend/SQLite test suite (22 tests)
.\.venv\Scripts\pytest.exe -v

# TypeScript check & production bundle
cd frontend
npx tsc --noEmit
npm run build
```

---

## Academic Disclaimer
Calibrated ML probabilities and heuristic warnings provide screening decision support only and do not establish legal proof of employer fraud. Always verify job offers through official corporate domains.
