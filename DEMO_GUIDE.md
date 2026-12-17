# JobShield AI — 5-Minute Live Faculty Demo Guide

## Pre-Demo Checklist
1. Run `.\start_jobshield.bat` (or ensure `127.0.0.1:8000` and `127.0.0.1:5173` are up).
2. Confirm http://127.0.0.1:5173/ opens cleanly and http://127.0.0.1:8000/api/health reports `status: "ok"`.
3. Optionally clear test records on the **History** page before starting so **Analytics** starts cleanly.

---

## 5-Minute Presentation Flow

### Minute 0:00 – 0:45 | Problem & Home Overview (`/`)
- Introduce the problem: online recruitment scams cost job seekers money and identity credentials, while historical datasets suffer from class imbalance (`4.84%` fraud) and duplicate-posting leakage.
- Highlight the **Home** page real-time held-out metrics (`91.49%` Quick AP, `89.79%` Detailed AP, `3,576` unseen test rows, `0` group overlap) and 3-step workflow.

### Minute 0:45 – 2:00 | Quick Scan & Explainable AI (`/scanner` → `/results`)
- Open **Scanner** (`Quick Scan` tab) and click **Load Suspicious Sample**.
- Click **Analyze Job Posting**.
- On **Results**, walk faculty through:
  1. **Overall Safety Assessment** (`High concern`) vs. separate **ML Risk Gauge** (`Potentially Fraudulent`, `99.75%`, threshold `29.85%`).
  2. **Contextual Risk Warnings** showing matched evidence sentences.
  3. **Highlighted Text** toggle between `Contextual Rule Evidence` and `Learned ML Phrases`.
  4. **Learned ML Feature Contributions** (`x_j * w_j` horizontal margin bars).

### Minute 2:00 – 3:15 | Hybrid Disagreement Demo (Polished Corporate Scam vs. Negated Benign)
- Return to **Scanner**, paste a professionally written scam circular:
  > *"Northbridge Global Logistics is expanding its remote procurement team. Successful applicants are required to purchase their own workstation and starter kit through our designated vendor prior to onboarding; expenses will be reimbursed on your first paycheck. Provide your bank account and routing number with your application, and submit a $65 administrative fee immediately."*
- Point out the **ML vs. Contextual Rule Disagreement** notice: the statistical ML model gives a low score (`9.59%`, `Likely Legitimate`) because the tone mimics corporate HR, while contextual rules catch `5` high-severity red flags and elevate **Overall Safety Assessment** to **`High concern`** without altering ML probabilities.
- Optionally test the negated benign control (*"We never charge recruitment fees. Equipment is provided free of charge. Bank details are collected after hiring for payroll."*): **`Low concern` (`2.57%` ML, `0` warnings)** — proving negation & timing guards prevent false positives.

### Minute 3:15 – 4:15 | Detailed Scan, Analytics & History (`/scanner` → `/analytics` → `/history`)
- Switch to **Detailed Scan** tab, click **Load Legitimate Sample**, and submit (`Likely Legitimate`, `Low concern`).
- Open **Analytics** to show live aggregated counts, distribution chart, and recent predictions table.
- Open **History** to demonstrate search, filter by risk level, sorting, and individual inspection/delete.

### Minute 4:15 – 5:00 | Model Performance & Methodology (`/performance` → `/about`)
- On **Performance**, toggle between **Quick Scan** and **Detailed Scan** to compare 5-fold `StratifiedGroupKFold` CV rankings against held-out test ROC/PR curves and the interactive confusion matrix.
- Close on **About** showing the 6-stage ML pipeline diagram and honest scope limitations.
