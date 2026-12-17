# JobShield AI — Final Experimental Results & Hybrid Audit

All metrics below come directly from saved experiment artifacts (`artifacts/cv_comparison.json`, `artifacts/tuning_summary.json`, `artifacts/metrics_summary.json`, `artifacts/hybrid_dev_audit.json`). Held-out test data (`3,576` postings) was evaluated once after freezing models and thresholds.

---

## 1. Dataset & Split Integrity
- **Dataset:** EMSCAD (`17,880` rows × `18` columns): `17,014` legitimate (`95.16%`), `866` fraudulent (`4.84%`, imbalance `19.65:1`).
- **Grouped Stratified 80/20 Split:**
  - **Development:** `14,304` rows (`693` fraudulent, `4.8448%`)
  - **Held-Out Test:** `3,576` rows (`173` fraudulent, `4.8378%`)
  - **Normalized Content Group Overlap:** `0` (`15,413` unique normalized `(title, description)` SHA-1 groups; `0` conflicting-label groups).

---

## 2. 5-Fold StratifiedGroupKFold CV Comparison (Development Set Only)

### Detailed Scan (`45,626` fold-average sparse features)
| Rank | Model | Average Precision (Mean ± Std) | ROC-AUC | Fraud F1 | Precision | Recall | Fit Time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **LinearSVC** | **0.8799 ± 0.0196** | 0.9853 | 0.8078 | 0.8582 | 0.7705 | 11.26 |
| 2 | VotingClassifier | 0.8654 ± 0.0216 | 0.9856 | 0.7806 | 0.8905 | 0.6998 | 13.63 |
| 3 | LogisticRegression | 0.8237 ± 0.0281 | 0.9832 | 0.7128 | 0.6201 | 0.8412 | 10.50 |
| 4 | RandomForest | 0.7583 ± 0.0246 | 0.9742 | 0.6492 | 0.7390 | 0.5815 | 12.27 |
| 5 | MultinomialNB | 0.5946 ± 0.0621 | 0.9439 | 0.1300 | 0.9185 | 0.0706 | 9.67 |
| 6 | DummyClassifier | 0.0484 ± 0.0002 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 9.66 |

### Quick Scan (`40,010` sparse features, text-only)
| Rank | Model | Average Precision (Mean ± Std) | ROC-AUC | Fraud F1 | Precision | Recall | Fit Time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | **LinearSVC** | **0.8723 ± 0.0402** | 0.9785 | 0.8113 | 0.9074 | 0.7388 | 10.76 |
| 2 | VotingClassifier | 0.8686 ± 0.0387 | 0.9810 | 0.7849 | 0.9386 | 0.6782 | 12.10 |
| 3 | LogisticRegression | 0.8488 ± 0.0385 | 0.9799 | 0.7564 | 0.7163 | 0.8109 | 10.17 |
| 4 | RandomForest | 0.7196 ± 0.0216 | 0.9671 | 0.6106 | 0.7053 | 0.5426 | 12.74 |
| 5 | MultinomialNB | 0.4184 ± 0.0694 | 0.9032 | 0.1886 | 0.5898 | 0.1125 | 9.90 |
| 6 | DummyClassifier | 0.0484 ± 0.0002 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 9.89 |

---

## 3. Selected Configurations, Calibration & Thresholds (Dev OOF)
| Mode | Selected Model & Params | CV AP (Before → After) | Calibrated OOF Brier | Strategy | Selected Threshold | OOF Precision / Recall / F1 |
|---|---|---:|---:|---|---:|---|
| **Detailed** | `LinearSVC(C=1.0, class_weight=None)` + 5-fold Sigmoid | `0.8799 → 0.8820` | `0.01425` | `max_recall_prec_085` | **`0.4002`** | `0.8506 / 0.7720 / 0.8094` |
| **Quick** | `LinearSVC(C=1.0, class_weight=None)` + 5-fold Sigmoid | `0.8723 → 0.8798` | `0.01375` | `max_recall_prec_085` | **`0.2985`** | `0.8510 / 0.7994 / 0.8244` |

---

## 4. Final Held-Out Test Set Evaluation (`3,576` Postings, `173` Fraud)
| Mode | Accuracy | Precision | Recall | Fraud F1 | ROC-AUC | Average Precision | Brier Score | Latency (ms/job) | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Detailed** | 0.9835 | 0.8800 | 0.7630 | 0.8173 | 0.9859 | 0.8979 | 0.01272 | 0.6651 | `[[3385, 18], [41, 132]]` |
| **Quick** | 0.9869 | 0.8580 | 0.8728 | 0.8653 | 0.9852 | 0.9149 | 0.01072 | 0.7195 | `[[3378, 25], [22, 151]]` |

*Reload Verification:* `max_reload_diff = 0.0` for both `.joblib` pipelines.

---

## 5. ML-Only vs. Contextual Rule vs. Hybrid Audit (Dev OOF, `14,304` Aligned Rows)
*Held-out test set untouched during rule auditing. Hybrid classification mappings defined strictly for audit comparison:*
- **Hybrid High Concern:** `ml_flag == 1 OR any_high_rule == 1`
- **Hybrid Caution or High:** `ml_flag == 1 OR ml_moderate == 1 OR any_rule == 1`

| Mode | System Variant | TP | FP | Precision | Recall | F1 | Incremental vs ML-Only |
|---|---|---:|---:|---:|---:|---:|---|
| **Quick** | ML-Only (`thr=0.2985`) | 553 | 97 | 0.8508 | 0.7980 | 0.8235 | Baseline |
| **Quick** | Rule-High-Only | 5 | 46 | 0.0980 | 0.0072 | 0.0134 | — |
| **Quick** | Rule-Any-Only | 5 | 53 | 0.0862 | 0.0072 | 0.0133 | — |
| **Quick** | Hybrid High Concern | 554 | 143 | 0.7948 | 0.7994 | 0.7971 | `+1 TP`, `+46 FP` (`ΔP -0.0560`, `ΔR +0.0014`) |
| **Quick** | Hybrid Caution/High | 575 | 242 | 0.7038 | 0.8297 | 0.7616 | `+22 TP`, `+145 FP` |
| **Detailed** | ML-Only (`thr=0.4002`) | 535 | 94 | 0.8506 | 0.7720 | 0.8094 | Baseline |
| **Detailed** | Rule-High-Only | 5 | 46 | 0.0980 | 0.0072 | 0.0134 | — |
| **Detailed** | Rule-Any-Only (incl. missing profile) | 470 | 2218 | 0.1749 | 0.6782 | 0.2780 | — |
| **Detailed** | Hybrid High Concern | 538 | 140 | 0.7935 | 0.7763 | 0.7848 | `+3 TP`, `+46 FP` (`ΔP -0.0571`, `ΔR +0.0043`) |
| **Detailed** | Hybrid Caution/High | 657 | 2252 | 0.2259 | 0.9481 | 0.3648 | `+122 TP`, `+2158 FP` |

**Audit Interpretation:** On historical EMSCAD postings (where contact emails/URLs were anonymized to `#EMAIL_...#`/`#URL_...#` and scams rarely used modern equipment-reimbursement or crypto schemes), contextual rules catch only `5/693` dev scams while adding `46` false positives (`0.34%` high-severity FP rate across `13,611` legitimate postings). Conversely, on modern professionally worded equipment-vendor and pre-offer-banking scams unseen in EMSCAD, contextual rules catch high-severity threats (`High concern`) even when the ML text classifier scores `< 15%`. This validates keeping ML probabilities and hybrid assessments separate rather than merging them into a single probability.
