# JobShield AI — Backend API Contracts (Phase 7 & 9)

**Base URL:** `http://127.0.0.1:8000/api`  
**OpenAPI Docs:** `http://127.0.0.1:8000/docs`  
**Startup Command (Windows):**
```powershell
.\.venv\Scripts\uvicorn.exe backend.app.main:app --host 127.0.0.1 --port 8000
```

---

## Endpoints Summary

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Service status, loaded modes (`["detailed", "quick"]`), exact thresholds, DB connectivity |
| `POST` | `/api/predict` | Analyze Quick Scan (`full_text`) or Detailed Scan (`title`, `description`, metadata); optional `save_history` (default `true`) |
| `GET` | `/api/models` | Contents of `artifacts/model_metadata.json` (model versions, hyperparams, thresholds, dataset stats) |
| `GET` | `/api/metrics` | Contents of `artifacts/metrics_summary.json` (CV comparison, tuning before/after, calibrated OOF, held-out test metrics & curves) |
| `GET` | `/api/analytics` | Real-time aggregations over SQLite `prediction_records` (`is_empty`, totals, `avg_risk_score`, `risk_distribution`, `mode_breakdown`, `daily_trends`, `recent_predictions`) |
| `GET` | `/api/history` | Paginated history query (`search`, `classification`, `risk_level`, `scan_mode`, `sort_by`, `sort_order`, `page`, `page_size`) |
| `GET` | `/api/history/{id}` | Full record with `input_payload` and `result_payload` |
| `DELETE` | `/api/history/{id}` | Delete single history record |
| `DELETE` | `/api/history` | Clear all stored prediction records |

---

## Request / Response Key Contracts

### `POST /api/predict`
- **Quick Scan (default):** `{"scan_mode": "quick", "full_text": "...", "save_history": true}` (`full_text` min 20 chars, max 30,000 chars).
- **Detailed Scan:** `{"scan_mode": "detailed", "title": "...", "description": "...", "company_profile": "...", "requirements": "...", "benefits": "...", "location": "...", "salary_range": "...", "employment_type": "...", "required_experience": "...", "required_education": "...", "industry": "...", "function": "...", "telecommuting": 0, "has_company_logo": 1, "has_questions": 0, "save_history": true}`.
- **Response Fields:** `history_id`, `saved_to_history`, `scan_mode`, `model_version`, `model_name`, `classification` (`"Potentially Fraudulent"` | `"Likely Legitimate"`), `predicted_label` (`0` | `1`), `fraud_probability`, `risk_score` (`0–100`), `risk_level` (`"High"` | `"Moderate"` | `"Low"`), `threshold_used`, `mean_linear_margin`, `processing_time_ms`, `display_title`, `display_text`, `top_positive_features[]`, `top_negative_features[]`, `highlighted_phrases[]`, `independent_warnings[]`, `verification_recommendations[]`, `disclaimer`, `explanation_note`.
- **Consistency Guarantee:** `predicted_label == 1` $\iff$ `fraud_probability >= threshold_used` $\iff$ `risk_level == "High"`.
